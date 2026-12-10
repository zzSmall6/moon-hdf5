///|
/// Options for rebuilding an HDF5 image without unreachable metadata, index
/// pages, heaps or raw-data holes.
///
/// `page_size` selects the persistent paged file-space strategy for the new
/// image. `reserve_bytes` installs a raw-space reserve when positive and zero
/// disables it. `keep_user_block` preserves the original user block verbatim.
#derive(Eq, @debug.Debug)
pub(all) struct Hdf5CompactionOptions {
  page_size : Int32
  reserve_bytes : Int32
  keep_user_block : Bool
}

///|
pub extend Hdf5CompactionOptions with Eq::{not_equal, equal}

///|
pub extend Hdf5CompactionOptions with @debug.Debug::{to_repr}

///|
pub fn Hdf5CompactionOptions::new() -> Self {
  { page_size: 0, reserve_bytes: 0, keep_user_block: true, }
}

///|
priv struct CompactNode {
  path : String
  address : UInt64
  kind : Hdf5ObjectKind
}

///|
priv struct CompactLink {
  parent_path : String
  link : GroupLink
}

///|
fn Hdf5File::compact_source(self : Hdf5File) -> &Hdf5Source {
  match self.source {
    Some(source) => source
    None => self.bytes
  }
}

///|
fn Hdf5File::compact_read_at(
  self : Hdf5File,
  offset : UInt64,
  length : Int32,
) -> Bytes raise Hdf5Error {
  guard offset <= 0x7FFFFFFFUL &&
    length >= 0 &&
    length.to_uint64() <= 0x7FFFFFFFUL - offset else {
    raise UnsupportedFeature("compaction read range is too large")
  }
  self.compact_source().read_at(offset, length)
}

///|
fn compact_normalize_datatype(
  datatype : Datatype,
  depth~ : Int32 = 0,
) -> Datatype raise Hdf5Error {
  guard depth < 16 else {
    raise UnsupportedFeature("compaction datatype is too deeply nested")
  }
  match datatype.class {
    6 => {
      let members : Array[CompoundMember] = []
      let mut offset = 0
      let mut layout_unchanged = true
      for field in datatype.compound_members {
        let member_type = compact_normalize_datatype(
          field.datatype,
          depth=depth + 1,
        )
        if member_type.size != field.datatype.size {
          layout_unchanged = false
        }
        members.push({
          name: field.name,
          offset: field.offset,
          datatype: member_type,
        })
      }
      if !layout_unchanged {
        for index in 0..<members.length() {
          members[index] = { ..members[index], offset, }
          offset = offset + members[index].datatype.size
        }
      } else {
        offset = datatype.size
      }
      { ..datatype, size: offset, compound_members: members, }
    }
    7 =>
      if datatype.version >= 4 {
        if datatype.reference_kind == 2 {
          Datatype::write_version4_object_reference()
        } else if datatype.reference_kind == 3 {
          Datatype::write_version4_region_reference()
        } else if datatype.reference_kind == 4 {
          Datatype::write_version4_attribute_reference()
        } else {
          raise UnsupportedFeature(
            "compaction cannot rewrite an unknown reference datatype",
          )
        }
      } else if datatype.reference_kind == 1 {
        Datatype::write_region_reference()
      } else if datatype.reference_kind == 0 {
        Datatype::write_object_reference()
      } else {
        raise UnsupportedFeature(
          "compaction cannot rewrite an unknown reference datatype",
        )
      }
    8 => {
      guard datatype.base_types.length() == 1 else {
        raise InvalidField("enum datatype has no base type")
      }
      let base = compact_normalize_datatype(
        datatype.base_types[0],
        depth=depth + 1,
      )
      { ..datatype, size: base.size, base_types: [base], }
    }
    9 => {
      guard datatype.base_types.length() == 1 else {
        raise InvalidField("variable-length datatype has no base type")
      }
      let base = compact_normalize_datatype(
        datatype.base_types[0],
        depth=depth + 1,
      )
      { ..datatype, version: 4, size: 16, base_types: [base], }
    }
    10 => {
      guard datatype.base_types.length() == 1 &&
        datatype.array_dimensions.length() > 0 else {
        raise InvalidField("array datatype has no base type or dimensions")
      }
      let base = compact_normalize_datatype(
        datatype.base_types[0],
        depth=depth + 1,
      )
      {
        ..datatype,
        version: 4,
        size: datatype_array_size(datatype.array_dimensions, base.size),
        base_types: [base],
        array_dimensions: datatype.array_dimensions.copy(),
      }
    }
    11 => {
      guard datatype.base_types.length() == 1 &&
        datatype.base_types[0].size <= 0x7FFFFFFF / 2 else {
        raise InvalidField("complex datatype has an invalid base type")
      }
      let base = compact_normalize_datatype(
        datatype.base_types[0],
        depth=depth + 1,
      )
      { ..datatype, version: 4, size: base.size * 2, base_types: [base], }
    }
    _ => datatype
  }
}

///|
fn compact_find_node(
  nodes : Array[CompactNode],
  address : UInt64,
) -> CompactNode? {
  for node in nodes {
    if node.address == address {
      return Some(node)
    }
  }
  None
}

///|
fn Hdf5File::collect_compact_tree(
  self : Hdf5File,
  path : String,
  address : UInt64,
  visited : Array[UInt64],
  nodes : Array[CompactNode],
  links : Array[CompactLink],
  depth : Int32,
) -> Unit raise Hdf5Error {
  guard depth < 128 else { raise InvalidField("group hierarchy is too deep") }
  if visited.contains(address) {
    return
  }
  visited.push(address)
  let header = self.object_header_at(address)
  let kind = object_kind(header)
  nodes.push({ path, address, kind, })
  if kind != Group {
    return
  }
  for link in self.links(header) {
    let normalized = if link.cache_type == 2U || link.cache_type == 64U {
      link
    } else {
      { ..link, cache_type: 0U, link_target: None, external_path: None, }
    }
    links.push({ parent_path: path, link: normalized, })
    if normalized.cache_type == 0U {
      self.collect_compact_tree(
        join_path(path, normalized.name),
        normalized.object_header_address,
        visited,
        nodes,
        links,
        depth + 1,
      )
    }
  }
}

///|
fn Hdf5File::compact_tree(
  self : Hdf5File,
) -> (Array[CompactNode], Array[CompactLink]) raise Hdf5Error {
  let nodes : Array[CompactNode] = []
  let links : Array[CompactLink] = []
  self.collect_compact_tree("/", self.root_address(), [], nodes, links, 0)
  (nodes, links)
}

///|
fn compact_value_pointer(
  file : Hdf5File,
  datatype : Datatype,
  value : DatasetValue,
) -> DatasetValue raise Hdf5Error {
  match value {
    Compound(fields) => {
      let converted : Array[CompoundFieldValue] = []
      for index in 0..<fields.length() {
        guard index < datatype.compound_members.length() else {
          raise InvalidField("compound value has too many fields")
        }
        converted.push({
          name: fields[index].name,
          value: compact_value_pointer(
            file,
            datatype.compound_members[index].datatype,
            fields[index].value,
          ),
        })
      }
      Compound(converted)
    }
    Elements(items) => {
      guard datatype.base_types.length() == 1 else {
        raise InvalidField("array value has no base datatype")
      }
      let converted : Array[DatasetValue] = []
      for item in items {
        converted.push(
          compact_value_pointer(file, datatype.base_types[0], item),
        )
      }
      Elements(converted)
    }
    Sequence(items) => {
      guard datatype.base_types.length() == 1 else {
        raise InvalidField("variable-length value has no base datatype")
      }
      let converted : Array[DatasetValue] = []
      for item in items {
        converted.push(
          compact_value_pointer(file, datatype.base_types[0], item),
        )
      }
      Sequence(converted)
    }
    Reference(reference) => {
      let reference_kind = if datatype.version >= 4 &&
        !reference_is_null(reference) {
        read_uint_at(reference, 0, 1, true).to_int()
      } else {
        datatype.reference_kind
      }
      if reference_kind == 0 || reference_kind == 2 {
        match file.resolve_object_reference(reference) {
          None => ObjectReference(None)
          Some(target) =>
            match target.path {
              Some(path) => ObjectReference(Some(path))
              None =>
                raise UnsupportedFeature(
                  "compaction cannot rewrite a reference to an unnamed object",
                )
            }
        }
      } else if reference_kind == 1 || reference_kind == 3 {
        match file.resolve_region_reference(reference) {
          None => RegionReference(None, RegionEmpty)
          Some(target) =>
            match target.path {
              Some(path) => RegionReference(Some(path), target.selection)
              None =>
                raise UnsupportedFeature(
                  "compaction cannot rewrite a region reference to an unnamed object",
                )
            }
        }
      } else {
        match file.resolve_attribute_reference(reference) {
          None => AttributeReference(None, "")
          Some(target) =>
            match target.path {
              Some(path) =>
                AttributeReference(Some(path), target.attribute_name)
              None =>
                raise UnsupportedFeature(
                  "compaction cannot rewrite an attribute reference to an unnamed object",
                )
            }
        }
      }
    }
    _ => value
  }
}

///|
fn compact_write_value(
  file : Hdf5File,
  datatype : Datatype,
  value : DatasetValue,
) -> DatasetValue raise Hdf5Error {
  compact_value_pointer(file, datatype, value)
}

///|
fn compact_write_values(
  file : Hdf5File,
  datatype : Datatype,
  values : DatasetValues,
) -> Hdf5WriteValues raise Hdf5Error {
  let normalized_datatype = compact_normalize_datatype(datatype)
  let items : Array[DatasetValue] = []
  match values {
    Integers(values) =>
      for value in values {
        items.push(SignedInteger(value))
      }
    UnsignedIntegers(values) =>
      for value in values {
        items.push(UnsignedInteger(value))
      }
    BigIntegers(values) =>
      for value in values {
        items.push(BigInteger(value))
      }
    Floats(values) =>
      for value in values {
        items.push(FloatingPoint(value))
      }
    Strings(values) =>
      for value in values {
        items.push(Text(value))
      }
    Enums(values) =>
      for value in values {
        items.push(Enumeration(value))
      }
    Structured(values) =>
      for value in values {
        items.push(compact_write_value(file, normalized_datatype, value))
      }
  }
  StructuredValues(normalized_datatype, items)
}

///|
fn compact_decode_fill_values(
  file : Hdf5File,
  datatype : Datatype,
  fill : Bytes,
) -> DatasetValues raise Hdf5Error {
  guard !fill.is_empty() else { return Structured([]) }
  decode_values(
    file.bytes,
    fill,
    1L,
    datatype,
    file.superblock.offset_size,
    file.superblock.length_size,
    file.superblock.base_address,
    source=file.source,
  )
}

///|
fn compact_fill_write_values(
  file : Hdf5File,
  datatype : Datatype,
  fill : Bytes,
) -> Hdf5WriteValues? raise Hdf5Error {
  if fill.is_empty() {
    return None
  }
  let values = compact_decode_fill_values(file, datatype, fill)
  Some(compact_write_values(file, datatype, values))
}

///|
fn compact_fill_value(
  file : Hdf5File,
  datatype : Datatype,
  fill : Bytes,
) -> DatasetValue? raise Hdf5Error {
  if fill.is_empty() {
    return None
  }
  let values = compact_decode_fill_values(file, datatype, fill)
  let normalized_datatype = compact_normalize_datatype(datatype)
  match values {
    Structured(items) if items.length() == 1 =>
      Some(compact_write_value(file, normalized_datatype, items[0]))
    Integers(items) if items.length() == 1 => Some(SignedInteger(items[0]))
    UnsignedIntegers(items) if items.length() == 1 =>
      Some(UnsignedInteger(items[0]))
    BigIntegers(items) if items.length() == 1 => Some(BigInteger(items[0]))
    Floats(items) if items.length() == 1 => Some(FloatingPoint(items[0]))
    Strings(items) if items.length() == 1 => Some(Text(items[0]))
    Enums(items) if items.length() == 1 => Some(Enumeration(items[0]))
    _ => raise InvalidField("compaction fill value has an invalid shape")
  }
}

///|
fn compact_maximum_dimensions(dataspace : Dataspace) -> Array[UInt64?]? {
  let mut extended = false
  for axis in 0..<dataspace.dimensions.length() {
    if dataspace.maximum_dimensions[axis] != dataspace.dimensions[axis] {
      extended = true
    }
  }
  if !extended {
    return None
  }
  let result : Array[UInt64?] = []
  for maximum in dataspace.maximum_dimensions {
    if maximum == 0xFFFFFFFFFFFFFFFFUL {
      result.push(None)
    } else {
      result.push(Some(maximum))
    }
  }
  Some(result)
}

///|
priv struct CompactDatasetValueSource {
  file : Hdf5File
  path : String
  datatype : Datatype
}

///|
impl Hdf5ValueSource for CompactDatasetValueSource with fn read_values(
  self : CompactDatasetValueSource,
  offset : Array[UInt64],
  dimensions : Array[UInt64],
) -> Hdf5WriteValues raise Hdf5Error {
  compact_read_source_values(
    self.file,
    self.path,
    self.datatype,
    offset,
    dimensions,
  )
}

///|
priv struct CompactDatasetChunkSource {
  file : Hdf5File
  path : String
  datatype : Datatype
}

///|
impl Hdf5ChunkSource for CompactDatasetChunkSource with fn read_chunk(
  self : CompactDatasetChunkSource,
  chunk_index : Int32,
  offset : Array[UInt64],
  dimensions : Array[UInt64],
) -> Hdf5WriteValues raise Hdf5Error {
  ignore(chunk_index)
  compact_read_source_values(
    self.file,
    self.path,
    self.datatype,
    offset,
    dimensions,
  )
}

///|
fn compact_read_source_values(
  file : Hdf5File,
  path : String,
  datatype : Datatype,
  offset : Array[UInt64],
  dimensions : Array[UInt64],
) -> Hdf5WriteValues raise Hdf5Error {
  let stride = Array::make(dimensions.length(), 1UL)
  let selected = file.read_dataset_selection(
    path,
    Hyperslab(offset.copy(), dimensions.copy(), stride),
  )
  compact_write_values(file, datatype, selected.values)
}

///|
fn compact_source_block_dimensions(
  dimensions : Array[UInt64],
  element_size : Int32,
) -> Array[UInt32] {
  let block_dimensions = Array::make(dimensions.length(), 1U)
  if dimensions.length() == 0 || element_size <= 0 {
    return block_dimensions
  }
  let target_bytes = 1048576L
  let mut budget = target_bytes / element_size.to_int64()
  if budget < 1L {
    budget = 1L
  }
  let mut axis = dimensions.length()
  while axis > 0 {
    axis = axis - 1
    let width = if dimensions[axis] == 0UL { 1UL } else { dimensions[axis] }
    let available = budget.reinterpret_as_uint64()
    let selected = if width < available { width } else { available }
    let encoded = if selected > 0xFFFFFFFFUL {
      0xFFFFFFFFU
    } else {
      selected.to_uint()
    }
    let block = if encoded == 0U { 1U } else { encoded }
    block_dimensions[axis] = block
    budget = budget / block.to_int64()
  }
  block_dimensions
}

///|
fn compact_write_plain_dataset(
  writer : Hdf5Writer,
  path : String,
  dimensions : Array[UInt64],
  values : Hdf5WriteValues,
  written_fill : Hdf5WriteValues?,
  compact : Bool,
) -> Unit raise Hdf5Error {
  let element_size = writer_value_element_size(values)
  let count = selection_element_count(dimensions)
  let fits_compact = element_size > 0 &&
    count >= 0 &&
    count <= 65524L / element_size.to_int64()
  if compact && fits_compact {
    match written_fill {
      Some(fill_value) =>
        writer.add_compact_dataset(path, dimensions, values, fill_value~)
      None => writer.add_compact_dataset(path, dimensions, values)
    }
  } else {
    match written_fill {
      Some(fill_value) =>
        writer.add_dataset(path, dimensions, values, fill_value~)
      None => writer.add_dataset(path, dimensions, values)
    }
  }
}

///|
fn compact_write_external_dataset(
  writer : Hdf5Writer,
  file : Hdf5File,
  node : CompactNode,
  header : ObjectHeader,
  metadata : DatasetMetadata,
  datatype : Datatype,
  fill : Bytes,
) -> Unit raise Hdf5Error {
  guard metadata.datatype.size == datatype.size else {
    raise UnsupportedFeature(
      "compaction cannot change the raw layout of external storage",
    )
  }
  guard header.first(msg_filter_pipeline) is None else {
    raise UnsupportedFeature("external storage cannot be filtered")
  }
  let parsed = parse_external_data_slots(
    file.compact_source(),
    header,
    file.superblock.offset_size,
    file.superblock.length_size,
    file.superblock.base_address,
  )
  let slots : Array[Hdf5ExternalSlot] = []
  for slot in parsed {
    slots.push({
      file_name: slot.name,
      file_offset: slot.file_offset,
      data_size: slot.data_size,
    })
  }
  let written_fill = compact_fill_write_values(file, metadata.datatype, fill)
  match written_fill {
    Some(fill_value) =>
      writer.add_external_dataset_from_datatype(
        node.path,
        metadata.dataspace.dimensions,
        datatype,
        slots,
        fill_value~,
      )
    None =>
      writer.add_external_dataset_from_datatype(
        node.path,
        metadata.dataspace.dimensions,
        datatype,
        slots,
      )
  }
}

///|
fn compact_write_dataset(
  writer : Hdf5Writer,
  file : Hdf5File,
  node : CompactNode,
) -> Unit raise Hdf5Error {
  let header = file.object_header_at(node.address)
  let metadata = read_dataset_metadata(
    header,
    file.superblock.offset_size,
    file.superblock.length_size,
  )
  let datatype = compact_normalize_datatype(metadata.datatype)
  let fill = dataset_fill_value(header, metadata.datatype)
  if header.first(msg_external_data_files) is Some(_) {
    compact_write_external_dataset(
      writer, file, node, header, metadata, datatype, fill,
    )
    return
  }
  match metadata.layout.kind() {
    Unknown =>
      raise UnsupportedFeature("compaction cannot rewrite an unknown layout")
    Virtual => {
      let mappings = read_virtual_mappings(file, metadata.layout)
      match compact_fill_value(file, metadata.datatype, fill) {
        Some(fill_value) =>
          match compact_maximum_dimensions(metadata.dataspace) {
            Some(maximum) =>
              writer.add_virtual_dataset(
                node.path,
                metadata.dataspace.dimensions,
                datatype,
                mappings,
                fill_value~,
                maximum_dimensions=maximum,
              )
            None =>
              writer.add_virtual_dataset(
                node.path,
                metadata.dataspace.dimensions,
                datatype,
                mappings,
                fill_value~,
              )
          }
        None =>
          match compact_maximum_dimensions(metadata.dataspace) {
            Some(maximum) =>
              writer.add_virtual_dataset(
                node.path,
                metadata.dataspace.dimensions,
                datatype,
                mappings,
                maximum_dimensions=maximum,
              )
            None =>
              writer.add_virtual_dataset(
                node.path,
                metadata.dataspace.dimensions,
                datatype,
                mappings,
              )
          }
      }
    }
    _ => {
      if metadata.dataspace.kind == Null {
        writer.add_null_dataset(node.path, datatype)
        return
      }
      let written_fill = compact_fill_write_values(
        file,
        metadata.datatype,
        fill,
      )
      if metadata.layout.kind() == Chunked {
        let filters = match header.first(msg_filter_pipeline) {
          Some(message) =>
            patch_write_filters(
              parse_filters(message, custom_filters=file.custom_filters),
              datatype,
              writer_chunk_element_count(metadata.layout.chunk_dimensions),
              metadata.layout.chunk_dimensions,
              fill,
              file.custom_filters,
            )
          None => []
        }
        let prototype = StructuredValues(datatype, [])
        let source : &Hdf5ChunkSource = CompactDatasetChunkSource::{
          file,
          path: node.path,
          datatype: metadata.datatype,
        }
        match compact_maximum_dimensions(metadata.dataspace) {
          Some(maximum) =>
            match written_fill {
              Some(fill_value) =>
                writer.add_extensible_dataset_from_source(
                  node.path,
                  metadata.dataspace.dimensions,
                  maximum,
                  metadata.layout.chunk_dimensions,
                  prototype,
                  source,
                  fill_value~,
                  filters~,
                )
              None =>
                writer.add_extensible_dataset_from_source(
                  node.path,
                  metadata.dataspace.dimensions,
                  maximum,
                  metadata.layout.chunk_dimensions,
                  prototype,
                  source,
                  filters~,
                )
            }
          None =>
            match written_fill {
              Some(fill_value) =>
                writer.add_chunked_dataset_from_source(
                  node.path,
                  metadata.dataspace.dimensions,
                  metadata.layout.chunk_dimensions,
                  prototype,
                  source,
                  fill_value~,
                  filters~,
                )
              None =>
                writer.add_chunked_dataset_from_source(
                  node.path,
                  metadata.dataspace.dimensions,
                  metadata.layout.chunk_dimensions,
                  prototype,
                  source,
                  filters~,
                )
            }
        }
      } else if metadata.layout.kind() != Compact {
        let prototype = StructuredValues(datatype, [])
        let block_dimensions = compact_source_block_dimensions(
          metadata.dataspace.dimensions,
          datatype.size,
        )
        let source : &Hdf5ValueSource = CompactDatasetValueSource::{
          file,
          path: node.path,
          datatype: metadata.datatype,
        }
        match written_fill {
          Some(fill_value) =>
            writer.add_dataset_from_source(
              node.path,
              metadata.dataspace.dimensions,
              block_dimensions,
              prototype,
              source,
              fill_value~,
            )
          None =>
            writer.add_dataset_from_source(
              node.path,
              metadata.dataspace.dimensions,
              block_dimensions,
              prototype,
              source,
            )
        }
      } else {
        compact_write_plain_dataset(
          writer,
          node.path,
          metadata.dataspace.dimensions,
          compact_write_values(
            file,
            metadata.datatype,
            file.read_dataset(node.path).values,
          ),
          written_fill,
          true,
        )
      }
    }
  }
}

///|
fn compact_write_attributes(
  writer : Hdf5Writer,
  file : Hdf5File,
  node : CompactNode,
) -> Unit raise Hdf5Error {
  for attribute in file.attributes(node.path) {
    if attribute.dataspace.kind == Null {
      writer.add_null_attribute(
        node.path,
        attribute.name,
        compact_normalize_datatype(attribute.datatype),
      )
      continue
    }
    let values = match attribute.values {
      Some(values) => values
      None => raise InvalidField("compaction attribute has no values")
    }
    writer.add_attribute_with_dataspace(
      node.path,
      attribute.name,
      attribute.dataspace.dimensions,
      attribute.dataspace.kind,
      compact_write_values(file, attribute.datatype, values),
    )
  }
}

///|
fn compact_write_links(
  writer : Hdf5Writer,
  links : Array[CompactLink],
  nodes : Array[CompactNode],
) -> Unit raise Hdf5Error {
  for item in links {
    let link = item.link
    if link.cache_type == 0U {
      let target = match compact_find_node(nodes, link.object_header_address) {
        Some(target) => target
        None =>
          raise InvalidField("compaction hard link target is not reachable")
      }
      let path = join_path(item.parent_path, link.name)
      if path != target.path {
        writer.add_hard_link(item.parent_path, link.name, target.path)
      }
    } else if link.cache_type == 1U || link.cache_type == 2U {
      let target = match link.link_target {
        Some(target) => target
        None => raise InvalidField("compaction soft link has no target")
      }
      writer.add_soft_link(item.parent_path, link.name, target)
    } else if link.cache_type == 64U {
      let target_file = match link.link_target {
        Some(target) => target
        None => raise InvalidField("compaction external link has no file")
      }
      let target_path = match link.external_path {
        Some(target) => target
        None => raise InvalidField("compaction external link has no path")
      }
      writer.add_external_link(
        item.parent_path,
        link.name,
        target_file,
        target_path,
      )
    } else {
      raise UnsupportedFeature("compaction cannot rewrite an unknown link type")
    }
  }
}

///|
fn compact_copy_user_block(
  file : Hdf5File,
  sink : &Hdf5Sink,
  length : Int32,
) -> Unit raise Hdf5Error {
  let chunk_size = 1048576
  let mut offset = 0
  while offset < length {
    let remaining = length - offset
    let count = if remaining < chunk_size { remaining } else { chunk_size }
    sink.write_at(
      offset.to_uint64(),
      file.compact_read_at(offset.to_uint64(), count),
    )
    offset = offset + count
  }
}

///|
/// Rebuilds a compact HDF5 image containing only reachable objects and their
/// live storage into a random-access sink.
///
/// Dataset values are read from either a bytes-backed or source-backed file in
/// bounded logical blocks; the writer emits metadata and payloads directly to
/// `sink`. Compact datasets remain inline, chunked datasets are re-read one
/// chunk at a time, and contiguous datasets use bounded value-source blocks.
/// Attribute values and layout metadata remain resident. The sink is reset
/// before writing and may be partially written if an encoding or I/O error
/// occurs.
///
/// The rewrite preserves groups, hard/soft/external links, dataset shapes and
/// values, supported layouts, filters, attributes, committed datatypes and
/// resolvable references. Obsolete object headers, metadata heaps, index
/// pages, abandoned chunks and interior holes are not copied. The original
/// user block is retained by default.
///
/// `options.page_size` and `options.reserve_bytes` select file-space settings
/// for continued HDF5 writes. A positive reserve is page-aligned when paged
/// allocation is selected. The sink must not alias the input file.
pub fn Hdf5File::compact_to(
  self : Hdf5File,
  sink : &Hdf5Sink,
  options? : Hdf5CompactionOptions,
) -> Unit raise Hdf5Error {
  let (nodes, links) = self.compact_tree()
  let writer = Hdf5Writer::new()
  for filter in self.custom_filters {
    writer.add_custom_filter(filter)
  }
  let original_page_size = match self.file_space_info() {
    Some(info) if info.strategy == Paged => info.page_size.to_int()
    _ => 0
  }
  let (page_size, reserve_bytes, keep_user_block) = match options {
    Some(options) =>
      (options.page_size, options.reserve_bytes, options.keep_user_block)
    None => (original_page_size, 0, true)
  }
  if page_size > 0 {
    writer.set_file_space_page_size(page_size)
  }
  if reserve_bytes > 0 || page_size > 0 {
    writer.set_file_space_reserve(reserve_bytes)
  }
  if keep_user_block && self.superblock.base_address > 0UL {
    guard self.superblock.base_address <= 0x7FFFFFFFUL else {
      raise UnsupportedFeature("compaction user block is too large")
    }
    writer.set_user_block(self.superblock.base_address.to_int())
  }
  for node in nodes {
    if node.kind == Group {
      writer.add_group(node.path)
    }
  }
  for node in nodes {
    if node.kind == Datatype {
      let header = self.object_header_at(node.address)
      let message = match header.first(msg_datatype) {
        Some(message) => message
        None => raise InvalidField("committed datatype has no datatype message")
      }
      writer.add_committed_datatype(
        node.path,
        compact_normalize_datatype(parse_datatype_data(message.data)),
      )
    }
  }
  for node in nodes {
    if node.kind == Dataset {
      compact_write_dataset(writer, self, node)
    }
  }
  for node in nodes {
    compact_write_attributes(writer, self, node)
  }
  compact_write_links(writer, links, nodes)
  writer.write_to(sink)
  if keep_user_block && self.superblock.base_address > 0UL {
    compact_copy_user_block(self, sink, self.superblock.base_address.to_int())
  }
}

///|
/// Rebuilds a compact HDF5 image containing only reachable objects and their
/// live storage.
///
/// This is the in-memory counterpart to `compact_to`; it requires a
/// bytes-backed input and returns the complete output image. Use `compact_to`
/// for source-backed or large files whose output should not be materialized as
/// one `Bytes` value.
pub fn Hdf5File::compact(
  self : Hdf5File,
  options? : Hdf5CompactionOptions,
) -> Bytes raise Hdf5Error {
  guard self.source is None else {
    raise InvalidArgument(
      "in-memory compaction requires a bytes-backed Hdf5File; use compact_to",
    )
  }
  let sink = Hdf5MemorySink::new()
  match options {
    Some(value) => self.compact_to(sink, options=value)
    None => self.compact_to(sink)
  }
  sink.to_bytes()
}
