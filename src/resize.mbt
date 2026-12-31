///|
fn encode_resized_dataspace(
  dimensions : Array[UInt64],
  maximum_dimensions : Array[UInt64],
  length_size : Int32,
) -> Bytes raise Hdf5Error {
  guard length_size == 2 || length_size == 4 || length_size == 8 else {
    raise UnsupportedAddressSize(length_size)
  }
  guard dimensions.length() > 0 &&
    dimensions.length() <= 32 &&
    dimensions.length() == maximum_dimensions.length() else {
    raise InvalidArgument("resized dataspace rank is invalid")
  }
  let limit = if length_size == 8 {
    0xFFFFFFFFFFFFFFFFUL
  } else {
    (1UL << (8 * length_size)) - 1UL
  }
  for axis in 0..<dimensions.length() {
    guard dimensions[axis] < limit &&
      dimensions[axis] <= maximum_dimensions[axis] &&
      (
        maximum_dimensions[axis] <= limit ||
        maximum_dimensions[axis] == 0xFFFFFFFFFFFFFFFFUL
      ) else {
      raise InvalidArgument("resized dataspace extent is out of range")
    }
  }
  let buffer = @buffer.Buffer::Buffer(
    size_hint=4 + dimensions.length() * length_size * 2,
  )
  buffer.write_byte(b'\x02')
  buffer.write_byte(dimensions.length().to_byte())
  buffer.write_byte(b'\x01')
  buffer.write_byte(b'\x01')
  for dimension in dimensions {
    write_uint_width(buffer, dimension, length_size)
  }
  for dimension in maximum_dimensions {
    write_uint_width(buffer, dimension, length_size)
  }
  buffer.to_bytes()
}

///|
/// Initializes implicit-index chunks exposed by growth with the dataset fill
/// value. HDF5 reserves the full maximum-grid address span, but slots outside
/// the old current grid may still contain zero padding.
fn Hdf5File::initialize_implicit_growth(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
  dimensions : Array[UInt64],
) -> Bytes raise Hdf5Error {
  let layout = metadata.layout
  guard layout.chunk_index is Implicit else { return self.bytes }
  let old_dimensions = metadata.dataspace.dimensions
  let rank = old_dimensions.length()
  guard dimensions.length() == rank &&
    layout.chunk_dimensions.length() == rank &&
    metadata.dataspace.maximum_dimensions.length() == rank else {
    raise InvalidField("implicit chunk growth rank does not match")
  }
  let mut grows = false
  for axis in 0..<rank {
    if dimensions[axis] > old_dimensions[axis] {
      grows = true
    }
  }
  if !grows {
    return self.bytes
  }
  guard header.first(msg_filter_pipeline) is None else {
    raise InvalidField("implicit chunks cannot have filters")
  }
  let absent = btree_v1_undefined_address(self.superblock.offset_size)
  let current_grid : Array[Int64] = []
  let maximum_grid : Array[Int64] = []
  let mut total = 1L
  let mut maximum_total = 1L
  for axis in 0..<rank {
    let width = layout.chunk_dimensions[axis].to_int64()
    let current = dimensions[axis]
    let maximum = metadata.dataspace.maximum_dimensions[axis]
    guard width > 0L && current <= maximum && maximum <= 0x7FFFFFFFUL else {
      raise InvalidField(
        "implicit chunk growth exceeds bounded maximum extents",
      )
    }
    let count = (current.reinterpret_as_int64() + width - 1L) / width
    let maximum_count = (maximum.reinterpret_as_int64() + width - 1L) / width
    guard count > 0L &&
      maximum_count > 0L &&
      total <= 0x7FFFFFFFL / count &&
      maximum_total <= 0x7FFFFFFFL / maximum_count else {
      raise InvalidField("implicit chunk growth grid is too large")
    }
    current_grid.push(count)
    maximum_grid.push(maximum_count)
    total = total * count
    maximum_total = maximum_total * maximum_count
  }
  let chunk_size = chunk_byte_size(
    layout.chunk_dimensions,
    metadata.datatype.size,
  )
  let chunk_elements = product(
    layout.chunk_dimensions.map(width => width.to_int64()),
  )
  let fill = effective_fill_element(header, metadata.datatype)
  let fill_chunk = FixedArray::make(chunk_size, b'\x00')
  write_repeated_element(fill_chunk, fill)
  let output = self.bytes.to_fixedarray()
  if layout.data_address == absent {
    guard maximum_total <= 0x7FFFFFFFL / chunk_size.to_int64() else {
      raise UnsupportedFeature("implicit chunk storage is too large")
    }
    let storage_size = maximum_total.to_int() * chunk_size
    let storage = FixedArray::make(storage_size, b'\x00')
    let fill_bytes = Bytes::from_array(fill_chunk.copy())
    for linear in 0..<total.to_int() {
      let coordinates : Array[Int64] = Array::make(rank, 0L)
      let mut remaining = linear.to_int64()
      let mut axis = rank
      while axis > 0 {
        axis = axis - 1
        coordinates[axis] = remaining % current_grid[axis]
        remaining = remaining / current_grid[axis]
      }
      let mut stored_index = 0L
      for dimension in 0..<rank {
        stored_index = stored_index * maximum_grid[dimension] +
          coordinates[dimension]
      }
      storage.blit_from_bytes(
        stored_index.to_int() * chunk_size,
        fill_bytes,
        0,
        chunk_size,
      )
    }
    let tail = @buffer.Buffer::Buffer()
    let offset = append_aligned_bytes_to_tail(
      tail,
      self.bytes.length(),
      Bytes::from_array(storage),
      "allocate implicit chunk storage",
    )
    let address = file_offset_to_stored_address(
      offset,
      self.superblock.base_address,
    )
    guard layout.data_address_offset >= 0 && layout.data_address_width >= 1 else {
      raise UnsupportedFeature(
        "implicit layout does not expose a writable address field",
      )
    }
    patch_little_endian_uint(
      output,
      layout.data_address_offset,
      layout.data_address_width,
      address,
      "implicit chunk storage address",
    )
    let message = match header.first(msg_data_layout) {
      Some(message) => message
      None =>
        raise InvalidField(
          "dataset is missing a required object header message",
        )
    }
    if message.checksum_offset >= 0 {
      patch_metadata_checksum_in_place(
        output,
        message.chunk_start,
        message.checksum_offset,
      )
    }
    return self.finish_appended_image(output, tail)
  }
  let start = address_to_offset(
    layout.data_address,
    self.superblock.base_address,
  )
  let mut changed = false
  for linear in 0..<total.to_int() {
    let offsets : Array[UInt64] = Array::make(rank, 0UL)
    let coordinates : Array[Int64] = Array::make(rank, 0L)
    let mut remaining = linear.to_int64()
    let mut wholly_new = false
    let mut exposed = false
    let mut axis = rank
    while axis > 0 {
      axis = axis - 1
      let coordinate = remaining % current_grid[axis]
      remaining = remaining / current_grid[axis]
      coordinates[axis] = coordinate
      let offset = coordinate * layout.chunk_dimensions[axis].to_int64()
      offsets[axis] = offset.reinterpret_as_uint64()
      let width = layout.chunk_dimensions[axis].to_int64()
      if offset >= old_dimensions[axis].reinterpret_as_int64() {
        wholly_new = true
        exposed = true
      } else if offset + width > old_dimensions[axis].reinterpret_as_int64() {
        exposed = true
      }
    }
    if !exposed {
      continue
    }
    let mut stored_index = 0L
    for dimension in 0..<rank {
      stored_index = stored_index * maximum_grid[dimension] +
        coordinates[dimension]
    }
    let address = layout.data_address +
      (stored_index * chunk_size.to_int64()).reinterpret_as_uint64()
    let position = start + stored_index.to_int() * chunk_size
    let chunk = if wholly_new {
      fill_chunk.copy()
    } else {
      let existing = self.space_read(address, chunk_size).to_fixedarray()
      for element in 0..<chunk_elements.to_int() {
        let mut remaining = element.to_int64()
        let mut outside = false
        let mut axis = rank
        while axis > 0 {
          axis = axis - 1
          let coordinate = remaining % layout.chunk_dimensions[axis].to_int64()
          remaining = remaining / layout.chunk_dimensions[axis].to_int64()
          let global = offsets[axis].reinterpret_as_int64() + coordinate
          if global >= old_dimensions[axis].reinterpret_as_int64() {
            outside = true
          }
        }
        if outside {
          let element_start = element * metadata.datatype.size
          for byte_index in 0..<metadata.datatype.size {
            existing[element_start + byte_index] = fill[byte_index]
          }
        }
      }
      existing
    }
    output.blit_from_bytes(position, Bytes::from_array(chunk), 0, chunk_size)
    changed = true
  }
  if changed {
    output.unsafe_reinterpret_as_bytes()
  } else {
    self.bytes
  }
}

///|
/// Changes the shape of an existing resizable chunked dataset and returns a
/// new byte image.
///
/// The object header address, links, attributes, datatype, filters and chunk
/// index kind are preserved. The dataspace is rewritten through the normal
/// append-only object-header continuation path. Existing chunks keep their
/// coordinates and values; newly exposed elements are read as the dataset fill
/// value. Shrinking discards values outside the new extent, including partial
/// chunks, and removes fully excluded chunks from v1 B-tree, fixed-array,
/// extensible-array or v2 B-tree indexes. A single-chunk index is cleared when
/// the new extent reaches zero. Fixed-array and single-chunk datasets may resize
/// only within their declared maximum extent. A persistent aggregate raw
/// manager enables conservative payload reclamation; otherwise unreferenced
/// bytes remain allocated.
/// Heap-backed values clone their descriptors into independent heap objects.
/// Nested variable-length values, compound/array fields and legacy or version-4
/// region/attribute references are traversed recursively. Sequences clone all
/// allocated retained chunks; strings and other boundary values clone only the
/// sanitized chunks. Heap collections no longer referenced by a surviving value
/// are released; shared collections remain. Heap sanitization supports
/// shuffle/deflate. Same-file version-4 object references remain inline.
/// Replaced v1/v2 B-tree metadata is reused or released; dead fixed-array data
/// blocks and unreferenced extensible-array data, super and index blocks are
/// reclaimed. Mixed growth/shrink retains only the intersection
/// of the old and new extents.
///
/// Only bytes-backed files and chunked datasets with a single-chunk, implicit,
/// fixed-array, extensible-array, version-2 B-tree or legacy version-1 B-tree
/// index are supported. Each new dimension must not exceed the dataspace
/// maximum. Implicit indexes retain their maximum-grid dense span, sanitize
/// discarded values and fill newly exposed elements during growth; no implicit
/// chunk bytes are reclaimed. Compact, contiguous, external, virtual and scalar
/// or null dataspaces are rejected.
pub fn Hdf5File::resize_dataset(
  self : Hdf5File,
  path : String,
  dimensions : Array[UInt64],
) -> Bytes raise Hdf5Error {
  let old_heap_refs = self.reachable_global_heap_refs() catch { _ => [] }
  let bytes = self.resize_dataset_impl(path, dimensions, true)
  if old_heap_refs.is_empty() {
    return bytes
  }
  Hdf5File::parse(bytes).release_unreferenced_object_heaps(old_heap_refs)
}

///|
fn Hdf5File::resize_dataset_impl(
  self : Hdf5File,
  path : String,
  dimensions : Array[UInt64],
  sanitize : Bool,
) -> Bytes raise Hdf5Error {
  guard self.source is None else {
    raise InvalidArgument("dataset resize requires a bytes-backed Hdf5File")
  }
  let node = self.resolve(path)
  guard node.kind == Dataset else {
    raise InvalidField("object is not a dataset: " + path)
  }
  let header = self.object_header_at(node.address)
  let metadata = read_dataset_metadata(
    header,
    self.superblock.offset_size,
    self.superblock.length_size,
  )
  guard metadata.dataspace.kind == Simple else {
    raise UnsupportedFeature("dataset resize requires a simple dataspace")
  }
  guard metadata.layout.kind() == Chunked else {
    raise UnsupportedFeature("dataset resize requires chunked storage")
  }
  guard dimensions.length() == metadata.dataspace.dimensions.length() else {
    raise InvalidArgument("resized dataset rank does not match")
  }
  let resizable = match metadata.layout.chunk_index {
    ExtensibleArray(_) | BTreeV2(_) | BTreeV1 | FixedArray(_) | Single(_, _) =>
      true
    Implicit => true
  }
  guard resizable else {
    raise UnsupportedFeature("dataset chunk index does not support resizing")
  }
  for axis in 0..<dimensions.length() {
    let maximum = metadata.dataspace.maximum_dimensions[axis]
    guard dimensions[axis] <= maximum || maximum == 0xFFFFFFFFFFFFFFFFUL else {
      raise InvalidArgument("resized dataset exceeds its maximum dimensions")
    }
  }
  if dimensions == metadata.dataspace.dimensions {
    return self.bytes
  }
  if sanitize {
    let sanitized = self.sanitize_partial_shrink(header, metadata, dimensions)
    if sanitized != self.bytes {
      let file = Hdf5File::{
        bytes: sanitized,
        superblock: parse_superblock(sanitized),
        source: None,
        shared_messages: self.shared_messages,
        custom_filters: self.custom_filters,
        external_sources: self.external_sources,
      }
      return file.resize_dataset_impl(path, dimensions, false)
    }
  }
  let grown = self.initialize_implicit_growth(header, metadata, dimensions)
  let (prepared, reclaimed) = if grown == self.bytes {
    self.prepare_shrunk_storage(node, header, metadata, dimensions)
  } else {
    (grown, None)
  }
  if prepared != self.bytes {
    let file = Hdf5File::parse(prepared)
    let updated = file.object_header_at(node.address)
    let plan = object_header_rewrite_plan(
      prepared,
      address_to_offset(node.address, file.superblock.base_address),
      file.superblock.offset_size,
      file.superblock.length_size,
    )
    let message : RebuiltObjectMessage = {
      msg_type: msg_dataspace,
      flags: b'\x00',
      data: encode_resized_dataspace(
        dimensions,
        metadata.dataspace.maximum_dimensions,
        file.superblock.length_size,
      ),
      creation_order: 0UL,
    }
    return finish_chunk_space_patch(
      file.write_rebuilt_object_messages(
        node.address,
        updated,
        [msg_dataspace],
        [message],
        plan.track_order,
        @buffer.Buffer::Buffer(),
      ),
      reclaimed,
    )
  }
  let header_offset = address_to_offset(
    node.address,
    self.superblock.base_address,
  )
  let plan = object_header_rewrite_plan(
    self.bytes,
    header_offset,
    self.superblock.offset_size,
    self.superblock.length_size,
  )
  let message : RebuiltObjectMessage = {
    msg_type: msg_dataspace,
    flags: b'\x00',
    data: encode_resized_dataspace(
      dimensions,
      metadata.dataspace.maximum_dimensions,
      self.superblock.length_size,
    ),
    creation_order: 0UL,
  }
  let tail = @buffer.Buffer::Buffer()
  self.write_rebuilt_object_messages(
    node.address,
    header,
    [msg_dataspace],
    [message],
    plan.track_order,
    tail,
  )
}

///|
/// Appends a block at the trailing corner of an existing resizable dataset and
/// returns a new byte image.
///
/// An axis is growable when its maximum extent exceeds the current extent or
/// is unlimited. Growable axes advance by the appended block extent, while
/// fixed axes require the block extent to equal the current extent. The new
/// block is placed at the old shape's trailing corner; elements not covered by
/// the block use the dataset fill value.
///
/// Existing chunks are preserved and only the new chunk grid is written.
/// Fixed-array and single-chunk axes may grow only up to the declared maximum
/// extent. The appended values may use any datatype supported by value patching,
/// including variable-length, reference and nested structured values. External,
/// virtual, compact, contiguous, scalar and null datasets are rejected.
pub fn Hdf5File::append_dataset(
  self : Hdf5File,
  path : String,
  dimensions : Array[UInt64],
  values : Hdf5WriteValues,
) -> Bytes raise Hdf5Error {
  guard self.source is None else {
    raise InvalidArgument("dataset append requires a bytes-backed Hdf5File")
  }
  let node = self.resolve(path)
  guard node.kind == Dataset else {
    raise InvalidField("object is not a dataset: " + path)
  }
  let header = self.object_header_at(node.address)
  let metadata = read_dataset_metadata(
    header,
    self.superblock.offset_size,
    self.superblock.length_size,
  )
  guard metadata.dataspace.kind == Simple else {
    raise UnsupportedFeature("dataset append requires a simple dataspace")
  }
  guard metadata.layout.kind() == Chunked else {
    raise UnsupportedFeature("dataset append requires chunked storage")
  }
  let resizable = match metadata.layout.chunk_index {
    ExtensibleArray(_) | BTreeV2(_) | BTreeV1 | FixedArray(_) | Single(_, _) =>
      true
    Implicit => true
  }
  guard resizable else {
    raise UnsupportedFeature("dataset chunk index does not support resizing")
  }
  let rank = metadata.dataspace.dimensions.length()
  guard dimensions.length() == rank else {
    raise InvalidArgument("appended dataset rank does not match")
  }
  guard patch_values_match_datatype(values, metadata.datatype) else {
    raise InvalidArgument("appended values must match the dataset type")
  }
  validate_patch_write_values(dimensions, values)
  let new_dimensions = metadata.dataspace.dimensions.copy()
  let offsets = Array::make(rank, 0UL)
  let mut grows = false
  for axis in 0..<rank {
    let old_dimension = metadata.dataspace.dimensions[axis]
    let maximum = metadata.dataspace.maximum_dimensions[axis]
    let growable = maximum > old_dimension || maximum == 0xFFFFFFFFFFFFFFFFUL
    if !growable {
      guard dimensions[axis] == old_dimension else {
        raise InvalidArgument(
          "appended block must match fixed dataset dimensions",
        )
      }
    } else {
      guard old_dimension <= 0x7FFFFFFFUL - dimensions[axis] else {
        raise InvalidArgument("appended dataset dimension is too large")
      }
      let next = old_dimension + dimensions[axis]
      guard next <= maximum || maximum == 0xFFFFFFFFFFFFFFFFUL else {
        raise InvalidArgument("appended dataset exceeds its maximum dimensions")
      }
      offsets[axis] = old_dimension
      new_dimensions[axis] = next
      if next > old_dimension {
        grows = true
      }
    }
  }
  if !grows {
    return self.bytes
  }
  let resized_bytes = self.resize_dataset(path, new_dimensions)
  let resized_file = Hdf5File::parse(resized_bytes)
  let resized_node = resized_file.resolve(path)
  let resized_header = resized_file.object_header_at(resized_node.address)
  let resized_metadata = read_dataset_metadata(
    resized_header,
    resized_file.superblock.offset_size,
    resized_file.superblock.length_size,
  )
  let filters = match resized_header.first(msg_filter_pipeline) {
    Some(message) =>
      parse_filters(message, custom_filters=resized_file.custom_filters)
    None => []
  }
  let fill = dataset_fill_value(resized_header, resized_metadata.datatype)
  let full_payload = read_chunked_with_filters(
    resized_file.bytes,
    resized_metadata.layout,
    resized_metadata.dataspace,
    resized_metadata.datatype,
    resized_file.superblock.offset_size,
    resized_file.superblock.base_address,
    fill,
    filters,
    resized_file.superblock.length_size,
  ).to_fixedarray()
  let prefix_tail = @buffer.Buffer::Buffer()
  let appended_payload = resized_file.encode_dataset_patch_payload(
    values,
    resized_metadata.datatype,
    resized_header,
    true,
    prefix_tail,
  )
  let element_size = resized_metadata.datatype.size
  let block_count = writer_shape_count(dimensions)
  guard appended_payload.length() == block_count * element_size else {
    raise InvalidArgument("appended values do not match the block shape")
  }
  for index in 0..<block_count {
    let destination = match
      writer_linear_destination(index, dimensions, new_dimensions, offsets) {
      Some(destination) => destination
      None =>
        raise InvalidArgument("appended value is outside the dataset shape")
    }
    full_payload.blit_from_bytes(
      destination * element_size,
      appended_payload,
      index * element_size,
      element_size,
    )
  }
  resized_file.patch_chunked_dataset_payload(
    path,
    full_payload.unsafe_reinterpret_as_bytes(),
    values,
    prefix_tail.to_bytes(),
  )
}
