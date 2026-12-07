///|
fn Hdf5File::sanitize_partial_shrink(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
  dimensions : Array[UInt64],
) -> Bytes raise Hdf5Error {
  let mut shrinking = false
  let mut partial = false
  for axis in 0..<dimensions.length() {
    if dimensions[axis] < metadata.dataspace.dimensions[axis] {
      shrinking = true
      if dimensions[axis] % metadata.layout.chunk_dimensions[axis].to_uint64() !=
        0UL {
        partial = true
      }
    }
  }
  if !shrinking {
    return self.bytes
  }
  let heap_shrink = shrink_supported_heap(metadata.datatype)
  let sequence_shrink = metadata.datatype.class == 9 &&
    !metadata.datatype.vlen_is_string
  let implicit_shrink = metadata.layout.chunk_index is Implicit
  if !partial && !sequence_shrink && !implicit_shrink {
    return self.bytes
  }
  let filters = match header.first(msg_filter_pipeline) {
    Some(message) => parse_filters(message, custom_filters=self.custom_filters)
    None => []
  }
  if heap_shrink {
    guard filters.all(filter => filter.id == 1 || filter.id == 2) else {
      raise UnsupportedFeature(
        "heap-backed shrinking supports only shuffle and deflate filters",
      )
    }
  }
  let fill = effective_fill_element(header, metadata.datatype)
  let chunk_size = chunk_byte_size(
    metadata.layout.chunk_dimensions,
    metadata.datatype.size,
  )
  let records = if metadata.layout.chunk_index is Single(_, _) {
    if metadata.layout.data_address ==
      btree_v1_undefined_address(self.superblock.offset_size) {
      []
    } else {
      [
        single_chunk_slot_record(
          header,
          metadata,
          chunk_size,
          self.superblock.length_size,
        ),
      ]
    }
  } else {
    collect_raw_chunk_records(
      self.bytes,
      metadata.layout,
      metadata.dataspace,
      metadata.datatype,
      filters,
      self.superblock.offset_size,
      self.superblock.length_size,
      self.superblock.base_address,
    )
  }
  let space = self.chunk_space_patch(header, metadata)
  let output = self.bytes.to_fixedarray()
  let tail = @buffer.Buffer::Buffer()
  let absent = btree_v1_undefined_address(self.superblock.offset_size)
  let checksums : Array[(Int32, Int32)] = []
  let mut changed = false
  let mut rebuild_tree = false
  for index in 0..<records.length() {
    let record = records[index]
    if record.address == absent {
      continue
    }
    guard record.offsets.length() == dimensions.length() else {
      raise InvalidField("chunk record rank does not match resized dataset")
    }
    let mut outside = false
    let mut boundary = false
    for axis in 0..<dimensions.length() {
      let width = metadata.layout.chunk_dimensions[axis].to_uint64()
      guard record.offsets[axis] % width == 0UL else {
        raise InvalidField("chunk offset is not aligned to the chunk shape")
      }
      if record.offsets[axis] >= dimensions[axis] {
        outside = true
      } else if dimensions[axis] < metadata.dataspace.dimensions[axis] &&
        dimensions[axis] - record.offsets[axis] < width {
        boundary = true
      }
    }
    if outside {
      if !implicit_shrink {
        continue
      }
    } else if !boundary && !sequence_shrink {
      continue
    }
    let chunk = read_filtered_chunk(
      self.bytes,
      record.address,
      self.superblock.base_address,
      record.size,
      filters,
      record.mask,
      metadata.datatype.size,
      chunk_size,
    ).to_fixedarray()
    guard chunk.length() == chunk_size else {
      raise InvalidField("decoded chunk size does not match the chunk shape")
    }
    let mut chunk_changed = sequence_shrink
    for element in 0..<(chunk_size / metadata.datatype.size) {
      let mut remaining = element.to_uint64()
      let mut discarded = false
      let mut axis = dimensions.length()
      while axis > 0 {
        axis = axis - 1
        let width = metadata.layout.chunk_dimensions[axis].to_uint64()
        let coordinate = remaining % width
        remaining = remaining / width
        let retained = if dimensions[axis] < metadata.dataspace.dimensions[axis] {
          dimensions[axis]
        } else {
          metadata.dataspace.dimensions[axis]
        }
        if record.offsets[axis] >= retained ||
          coordinate >= retained - record.offsets[axis] {
          discarded = true
        }
      }
      if discarded {
        if heap_shrink {
          chunk_changed = true
        }
        let start = element * metadata.datatype.size
        for byte_index in 0..<metadata.datatype.size {
          if chunk[start + byte_index] != fill[byte_index] {
            chunk[start + byte_index] = fill[byte_index]
            chunk_changed = true
          }
        }
      }
    }
    if !chunk_changed {
      continue
    }
    if heap_shrink {
      self.clone_shrunk_heap_chunk(chunk, metadata.datatype, tail)
    }
    let encoded = if filters.is_empty() {
      chunk.unsafe_reinterpret_as_bytes()
    } else {
      let little_endian = patch_scaleoffset_needs_little_endian_input(
        filters,
        record.mask,
        metadata.datatype,
        metadata.datatype.size,
      )
      let payload = chunk.unsafe_reinterpret_as_bytes()
      encode_chunk_filters(
        if little_endian {
          patch_byteswap_elements(payload, metadata.datatype.size)
        } else {
          payload
        },
        patch_write_filters(
          filters,
          metadata.datatype,
          fill,
          self.custom_filters,
        ),
        record.mask,
        metadata.datatype.size,
        metadata.datatype,
        partial_shrink_filter_values(metadata.datatype),
        if little_endian {
          patch_byteswap_elements(fill, metadata.datatype.size)
        } else {
          fill
        },
        self.custom_filters,
      )
    }
    guard encoded.length() > 0 else {
      raise InvalidField("sanitized chunk encoded to an empty payload")
    }
    let size = encoded.length().to_uint64()
    let address = if size <= record.size {
      output.blit_from_bytes(
        address_to_offset(record.address, self.superblock.base_address),
        encoded,
        0,
        encoded.length(),
      )
      release_patch_chunk(space, record.address + size, record.size - size)
      record.address
    } else {
      let offset = self.allocate_patch_chunk(
        space,
        output,
        tail,
        self.bytes.length(),
        encoded,
      )
      release_patch_chunk(space, record.address, record.size)
      let address = file_offset_to_stored_address(
        offset,
        self.superblock.base_address,
      )
      patch_chunk_address_field(output, record, address)
      address
    }
    if size != record.size {
      if metadata.layout.chunk_index is BTreeV2(_) &&
        btree_integer_width(size) > record.stored_size_width {
        rebuild_tree = true
      } else {
        patch_stored_size_field(output, record, size)
      }
    }
    records[index] = { ..record, address, size, }
    if record.metadata_start >= 0 && record.metadata_checksum_offset >= 0 {
      let region = (record.metadata_start, record.metadata_checksum_offset)
      if !checksums.contains(region) {
        checksums.push(region)
      }
    }
    changed = true
  }
  if !changed {
    return self.bytes
  }
  for (start, checksum) in checksums {
    patch_metadata_checksum_in_place(output, start, checksum)
  }
  let bytes = if rebuild_tree {
    self.rebuild_existing_chunk_tree(header, metadata, records, output, tail)
  } else {
    self.finish_appended_image(output, tail)
  }
  finish_chunk_space_patch(bytes, space)
}

///|
fn partial_shrink_filter_values(datatype : Datatype) -> Hdf5WriteValues {
  match (datatype.class, datatype.size, datatype.signed) {
    (0, 1, true) => Int8Values([])
    (0, 2, true) => Int16Values([])
    (0, 4, true) => Int32Values([])
    (0, 8, true) => Int64Values([])
    (0, 1, false) => UInt8Values([])
    (0, 2, false) => UInt16Values([])
    (0, 4, false) => UInt32Values([])
    (0, 8, false) => UInt64Values([])
    (1, 4, _) => Float32Values([])
    (1, 8, _) => Float64Values([])
    _ => StructuredValues(datatype, [])
  }
}
