///|
fn Hdf5File::metadata_source(self : Hdf5File) -> &Hdf5Source {
  match self.source {
    Some(source) => source
    None => self.bytes
  }
}

///|
fn metadata_region(
  address : UInt64,
  size : UInt64,
) -> Hdf5FreeSection raise Hdf5Error {
  guard address != undefined_address &&
    address <= 0xFFFFFFFFFFFFFFFFUL - size &&
    size > 0UL &&
    size <= 0x7FFFFFFFUL else {
    raise InvalidField("invalid metadata storage extent")
  }
  { address, size, section_type: 0, }
}

///|
fn metadata_add_region(
  regions : Array[Hdf5FreeSection],
  address : UInt64,
  size : UInt64,
) -> Unit raise Hdf5Error {
  let region = metadata_region(address, size)
  for existing in regions {
    guard !(region.address < existing.address + existing.size &&
      existing.address < region.address + region.size) else {
      if existing.address == region.address && existing.size == region.size {
        return
      }
      raise InvalidField(
        "metadata storage extents overlap: " +
        region.address.to_string() +
        "+" +
        region.size.to_string() +
        " with " +
        existing.address.to_string() +
        "+" +
        existing.size.to_string(),
      )
    }
  }
  regions.push(region)
}

///|
fn metadata_add_regions(
  target : Array[Hdf5FreeSection],
  regions : Array[Hdf5FreeSection],
) -> Unit raise Hdf5Error {
  for region in regions {
    metadata_add_region(target, region.address, region.size)
  }
}

///|
fn Hdf5File::metadata_padding_is_zero(
  self : Hdf5File,
  address : UInt64,
  size : UInt64,
) -> Bool raise Hdf5Error {
  let offset = address_to_offset(address, self.superblock.base_address)
  let count = size.to_int()
  guard offset >= 0 && count >= 0 && offset + count <= self.bytes.length() else {
    return false
  }
  for index in 0..<count {
    if self.bytes.unsafe_get(offset + index) != b'\x00' {
      return false
    }
  }
  true
}

///|
/// Merges metadata extents across short zero-filled alignment gaps. Writer
/// layouts may reserve up to seven padding bytes between the header and direct
/// block of one metadata structure; reclaiming only the named extents would
/// leave that structure permanently too small to reuse as a unit.
fn Hdf5File::metadata_merge_alignment_padding(
  self : Hdf5File,
  sections : Array[Hdf5FreeSection],
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  if sections.length() < 2 || self.source is Some(_) {
    return sections
  }
  let sorted = sections.copy()
  sorted.sort_by(fn(left, right) { left.address.compare(right.address) })
  let result : Array[Hdf5FreeSection] = []
  for section in sorted {
    guard section.size > 0UL &&
      section.address <= 0xFFFFFFFFFFFFFFFFUL - section.size else {
      raise InvalidField("invalid metadata alignment extent")
    }
    if result.length() > 0 {
      let previous = result[result.length() - 1]
      let end = previous.address + previous.size
      guard section.address >= end else {
        raise InvalidField("metadata alignment extents overlap")
      }
      let gap = section.address - end
      if gap == 0UL || (gap < 8UL && self.metadata_padding_is_zero(end, gap)) {
        result[result.length() - 1] = {
          address: previous.address,
          size: section.address + section.size - previous.address,
          section_type: 0,
        }
        continue
      }
    }
    result.push({ ..section, section_type: 0, })
  }
  result
}

///|
fn Hdf5File::metadata_component_span(
  self : Hdf5File,
  sections : Array[Hdf5FreeSection],
) -> Hdf5FreeSection? raise Hdf5Error {
  if sections.is_empty() {
    return None
  }
  let sorted = sections.copy()
  sorted.sort_by(fn(left, right) { left.address.compare(right.address) })
  let start = sorted[0].address
  let mut end = start + sorted[0].size
  for index in 1..<sorted.length() {
    let section = sorted[index]
    guard section.address >= end else {
      raise InvalidField("metadata component extents overlap")
    }
    let gap = section.address - end
    if gap > 0UL && !(gap < 8UL && self.metadata_padding_is_zero(end, gap)) {
      return None
    }
    end = section.address + section.size
  }
  Some({ address: start, size: end - start, section_type: 0, })
}

///|
fn Hdf5File::dense_link_component_spans(
  self : Hdf5File,
  header : ObjectHeader,
) -> (Hdf5FreeSection?, Hdf5FreeSection?, Hdf5FreeSection?) raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  let undefined = heap_undefined_address(offset_size)
  let (_tracking, heap_address, name_index, order_index) = editable_link_storage(
    header, offset_size,
  )
  if heap_address == undefined {
    return (None, None, None)
  }
  let heap = self.metadata_component_span(
    fractal_heap_storage_sections(
      self.metadata_source(),
      heap_address,
      offset_size,
      length_size,
      self.superblock.base_address,
      custom_filters=self.custom_filters,
      include_free_space_manager=false,
    ),
  )
  let name = if name_index == undefined {
    None
  } else {
    self.metadata_component_span(
      v2_btree_storage_sections(
        self.metadata_source(),
        name_index,
        offset_size,
        length_size,
        self.superblock.base_address,
        [5],
        "link name index",
      ),
    )
  }
  let order = if order_index == undefined {
    None
  } else {
    self.metadata_component_span(
      v2_btree_storage_sections(
        self.metadata_source(),
        order_index,
        offset_size,
        length_size,
        self.superblock.base_address,
        [6],
        "link order index",
      ),
    )
  }
  (heap, name, order)
}

///|
fn Hdf5File::dense_attribute_component_spans(
  self : Hdf5File,
  header : ObjectHeader,
) -> (Hdf5FreeSection?, Hdf5FreeSection?, Hdf5FreeSection?) raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  let undefined = heap_undefined_address(offset_size)
  for message in header.find(msg_attribute_info) {
    let reader = Reader::new(message.data)
    guard reader.read_u8() == b'\x00' else {
      raise UnsupportedFeature("unsupported attribute info message version")
    }
    let flags = reader.read_u8().to_int()
    guard (flags & 0xFC) == 0 && (flags & 3) != 2 else {
      raise InvalidField("invalid attribute info flags")
    }
    if (flags & 1) != 0 {
      reader.skip(2)
    }
    let heap_address = reader.read_uint_le(offset_size)
    let name_index = reader.read_uint_le(offset_size)
    let order_index = if (flags & 2) != 0 {
      reader.read_uint_le(offset_size)
    } else {
      undefined
    }
    if heap_address == undefined {
      continue
    }
    let heap = self.metadata_component_span(
      fractal_heap_storage_sections(
        self.metadata_source(),
        heap_address,
        offset_size,
        length_size,
        self.superblock.base_address,
        custom_filters=self.custom_filters,
        include_free_space_manager=false,
      ),
    )
    let name = if name_index == undefined {
      None
    } else {
      self.metadata_component_span(
        v2_btree_storage_sections(
          self.metadata_source(),
          name_index,
          offset_size,
          length_size,
          self.superblock.base_address,
          [8],
          "attribute name index",
        ),
      )
    }
    let order = if order_index == undefined {
      None
    } else {
      self.metadata_component_span(
        v2_btree_storage_sections(
          self.metadata_source(),
          order_index,
          offset_size,
          length_size,
          self.superblock.base_address,
          [9],
          "attribute order index",
        ),
      )
    }
    return (heap, name, order)
  }
  (None, None, None)
}

///|
fn Hdf5File::object_header_storage_sections(
  self : Hdf5File,
  address : UInt64,
  header : ObjectHeader,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  let header_offset = address_to_offset(address, self.superblock.base_address)
  let plan = object_header_rewrite_plan(
    self.bytes,
    header_offset,
    offset_size,
    length_size,
  )
  let checksum = if plan.version == 2 { metadata_checksum_size } else { 0 }
  let initial_size = plan.body_start + plan.body_size + checksum - plan.offset
  let result : Array[Hdf5FreeSection] = []
  metadata_add_region(result, address, initial_size.to_uint64())
  for message in header.find(msg_object_continuation) {
    let reader = Reader::new(message.data)
    let continuation_address = reader.read_uint_le(offset_size)
    let continuation_length = reader.read_uint_le(length_size)
    metadata_add_region(result, continuation_address, continuation_length)
  }
  result
}

///|
fn Hdf5File::dense_link_storage_sections(
  self : Hdf5File,
  header : ObjectHeader,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  let undefined = heap_undefined_address(offset_size)
  let (_tracking, heap_address, name_index, order_index) = editable_link_storage(
    header, offset_size,
  )
  let result : Array[Hdf5FreeSection] = []
  if heap_address == undefined {
    return result
  }
  metadata_add_regions(
    result,
    fractal_heap_storage_sections(
      self.metadata_source(),
      heap_address,
      offset_size,
      length_size,
      self.superblock.base_address,
      custom_filters=self.custom_filters,
    ),
  )
  if name_index != undefined {
    metadata_add_regions(
      result,
      v2_btree_storage_sections(
        self.metadata_source(),
        name_index,
        offset_size,
        length_size,
        self.superblock.base_address,
        [5],
        "link name index",
      ),
    )
  }
  if order_index != undefined {
    metadata_add_regions(
      result,
      v2_btree_storage_sections(
        self.metadata_source(),
        order_index,
        offset_size,
        length_size,
        self.superblock.base_address,
        [6],
        "link order index",
      ),
    )
  }
  result
}

///|
fn Hdf5File::dense_attribute_storage_sections(
  self : Hdf5File,
  header : ObjectHeader,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  let undefined = heap_undefined_address(offset_size)
  let result : Array[Hdf5FreeSection] = []
  for message in header.find(msg_attribute_info) {
    let reader = Reader::new(message.data)
    guard reader.read_u8() == b'\x00' else {
      raise UnsupportedFeature("unsupported attribute info message version")
    }
    let flags = reader.read_u8().to_int()
    guard (flags & 0xFC) == 0 && (flags & 3) != 2 else {
      raise InvalidField("invalid attribute info flags")
    }
    if (flags & 1) != 0 {
      reader.skip(2)
    }
    let heap_address = reader.read_uint_le(offset_size)
    let name_index = reader.read_uint_le(offset_size)
    let order_index = if (flags & 2) != 0 {
      reader.read_uint_le(offset_size)
    } else {
      undefined
    }
    if heap_address == undefined {
      guard name_index == undefined && order_index == undefined else {
        raise InvalidField("attribute index is present without a fractal heap")
      }
      continue
    }
    metadata_add_regions(
      result,
      fractal_heap_storage_sections(
        self.metadata_source(),
        heap_address,
        offset_size,
        length_size,
        self.superblock.base_address,
        custom_filters=self.custom_filters,
      ),
    )
    if name_index != undefined {
      metadata_add_regions(
        result,
        v2_btree_storage_sections(
          self.metadata_source(),
          name_index,
          offset_size,
          length_size,
          self.superblock.base_address,
          [8],
          "attribute name index",
        ),
      )
    }
    if order_index != undefined {
      metadata_add_regions(
        result,
        v2_btree_storage_sections(
          self.metadata_source(),
          order_index,
          offset_size,
          length_size,
          self.superblock.base_address,
          [9],
          "attribute order index",
        ),
      )
    }
  }
  result
}

///|
fn v1_group_btree_node_size(
  btree_k : Int32,
  offset_size : Int32,
  length_size : Int32,
) -> Int32 raise Hdf5Error {
  let entries = btree_k.to_int64() * 2L
  let size = 8L +
    2L * offset_size.to_int64() +
    entries * (length_size.to_int64() + offset_size.to_int64()) +
    length_size.to_int64()
  guard size > 0L && size <= 0x7FFFFFFFL else {
    raise InvalidField("group B-tree node size is out of range")
  }
  size.to_int()
}

///|
fn v1_symbol_node_size(
  btree_k : Int32,
  offset_size : Int32,
  length_size : Int32,
) -> Int32 raise Hdf5Error {
  let entry = length_size.to_int64() + offset_size.to_int64() + 24L
  let size = 8L + btree_k.to_int64() * 2L * entry
  guard size > 0L && size <= 0x7FFFFFFFL else {
    raise InvalidField("symbol-table node size is out of range")
  }
  size.to_int()
}

///|
fn collect_v1_group_btree_sections(
  bytes : Bytes,
  address : UInt64,
  expected_level : Int32,
  offset_size : Int32,
  length_size : Int32,
  base_address : UInt64,
  leaf_k : Int32,
  internal_k : Int32,
  regions : Array[Hdf5FreeSection],
  visited : Array[UInt64],
) -> Unit raise Hdf5Error {
  guard !visited.contains(address) else { return }
  visited.push(address)
  let node_offset = address_to_offset(address, base_address)
  let node = Reader::at(bytes, node_offset)
  guard node.read_bytes(4) == b"TREE" else {
    raise InvalidField("expected group TREE signature")
  }
  guard node.read_u8().to_int() == 0 else {
    raise InvalidField("B-tree node is not a group node")
  }
  let level = node.read_u8().to_int()
  if expected_level >= 0 {
    guard level == expected_level else {
      raise InvalidField("unexpected group B-tree level")
    }
  }
  let node_k = if level == 0 { leaf_k } else { internal_k }
  metadata_add_region(
    regions,
    address,
    v1_group_btree_node_size(node_k, offset_size, length_size).to_uint64(),
  )
  let entries = node.read_u16_le().to_int()
  node.skip(2 * offset_size)
  let symbols : Array[UInt64] = []
  for _ in 0..<entries {
    node.skip(length_size)
    let child = node.read_uint_le(offset_size)
    if level > 0 {
      collect_v1_group_btree_sections(
        bytes,
        child,
        level - 1,
        offset_size,
        length_size,
        base_address,
        leaf_k,
        internal_k,
        regions,
        visited,
      )
    } else {
      symbols.push(child)
    }
  }
  for symbol in symbols {
    metadata_add_region(
      regions,
      symbol,
      v1_symbol_node_size(leaf_k, offset_size, length_size).to_uint64(),
    )
  }
}

///|
fn Hdf5File::symbol_table_storage_sections(
  self : Hdf5File,
  header : ObjectHeader,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let message = match header.first(msg_symbol_table) {
    Some(message) => message
    None => return []
  }
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  let table = parse_symbol_table_message(message, offset_size, length_size)
  let result : Array[Hdf5FreeSection] = []
  let heap_offset = address_to_offset(
    table.heap_address,
    self.superblock.base_address,
  )
  let heap = Reader::at(self.bytes, heap_offset)
  guard heap.read_bytes(4) == b"HEAP" && heap.read_u8() == b'\x00' else {
    raise InvalidField("expected local heap signature")
  }
  heap.skip(3)
  let data_size = heap.read_uint_le(length_size)
  heap.skip(length_size)
  let data_address = heap.read_uint_le(offset_size)
  metadata_add_region(
    result,
    table.heap_address,
    (8 + 2 * length_size + offset_size).to_uint64(),
  )
  metadata_add_region(result, data_address, data_size)
  collect_v1_group_btree_sections(
    self.bytes,
    table.btree_address,
    -1,
    offset_size,
    length_size,
    self.superblock.base_address,
    self.superblock.group_leaf_node_k.to_int(),
    self.superblock.group_internal_node_k.to_int(),
    result,
    [],
  )
  result
}

///|
fn Hdf5File::fixed_array_index_storage_sections(
  self : Hdf5File,
  layout : DataLayout,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  let header_offset = address_to_offset(
    layout.data_address,
    self.superblock.base_address,
  )
  let header_content = 8 + length_size + offset_size
  let header = Reader::at(self.bytes, header_offset)
  guard header.read_bytes(4) == b"FAHD" && header.read_u8() == b'\x00' else {
    raise InvalidField("invalid fixed array header")
  }
  let client = header.read_u8().to_int()
  let entry_size = header.read_u8().to_int()
  let page_bits = header.read_u8().to_int()
  guard page_bits > 0 && page_bits <= 31 && entry_size > 0 else {
    raise InvalidField("invalid fixed array header fields")
  }
  let maximum = header.read_uint_le(length_size)
  let block_address = header.read_uint_le(offset_size)
  guard maximum <= 0x7FFFFFFFUL else {
    raise InvalidField("fixed array entry count is too large")
  }
  let result : Array[Hdf5FreeSection] = []
  metadata_add_region(
    result,
    layout.data_address,
    (header_content + 4).to_uint64(),
  )
  if block_address == undefined_address {
    return result
  }
  let page_entries = 1UL << page_bits
  let paged = maximum > page_entries
  let page_count = (maximum + page_entries - 1UL) / page_entries
  let bitmap_size = if paged { ((page_count + 7UL) / 8UL).to_int() } else { 0 }
  let entries_storage = maximum * entry_size.to_uint64() +
    (if paged { page_count } else { 1UL }) * 4UL
  let block_size = (6 + offset_size).to_uint64() +
    (if paged { bitmap_size.to_uint64() + 4UL } else { 0UL }) +
    entries_storage
  ignore(client)
  metadata_add_region(result, block_address, block_size)
  result
}

///|
fn v1_chunk_btree_node_size(
  btree_k : Int32,
  offset_size : Int32,
  length_size : Int32,
  rank : Int32,
) -> Int32 raise Hdf5Error {
  ignore(length_size)
  btree_v1_node_size(rank, offset_size, btree_k * 2)
}

///|
fn collect_v1_chunk_btree_sections(
  bytes : Bytes,
  address : UInt64,
  expected_level : Int32,
  offset_size : Int32,
  length_size : Int32,
  rank : Int32,
  base_address : UInt64,
  btree_k : Int32,
  regions : Array[Hdf5FreeSection],
  visited : Array[UInt64],
) -> Unit raise Hdf5Error {
  guard !visited.contains(address) else { return }
  visited.push(address)
  metadata_add_region(
    regions,
    address,
    v1_chunk_btree_node_size(btree_k, offset_size, length_size, rank).to_uint64(),
  )
  let node_offset = address_to_offset(address, base_address)
  let node = Reader::at(bytes, node_offset)
  guard node.read_bytes(4) == b"TREE" else {
    raise InvalidField("expected chunk TREE signature")
  }
  guard node.read_u8().to_int() == 1 else {
    raise InvalidField("B-tree node is not a chunk node")
  }
  let level = node.read_u8().to_int()
  if expected_level >= 0 {
    guard level == expected_level else {
      raise InvalidField("unexpected chunk B-tree level")
    }
  }
  let entries = node.read_u16_le().to_int()
  node.skip(2 * offset_size)
  let key_size = 8 + (rank + 1) * 8
  for _ in 0..<entries {
    node.skip(key_size)
    let child = node.read_uint_le(offset_size)
    if level > 0 {
      collect_v1_chunk_btree_sections(
        bytes,
        child,
        level - 1,
        offset_size,
        length_size,
        rank,
        base_address,
        btree_k,
        regions,
        visited,
      )
    }
  }
}

///|
fn extensible_data_block_size(
  config : ExtensibleArrayConfig,
  count : Int64,
  offset_size : Int32,
  entry_size : Int32,
) -> Int64 raise Hdf5Error {
  let prefix = 6L +
    offset_size.to_int64() +
    ((config.max_bits + 7) / 8).to_int64()
  let page_size = 1L << config.page_bits
  let size = if count <= page_size {
    prefix + count * entry_size.to_int64() + 4L
  } else {
    let pages = (count + page_size - 1L) / page_size
    let page_bytes = page_size * entry_size.to_int64() + 4L
    let last = count % page_size
    prefix +
    4L +
    (pages - 1L) * page_bytes +
    (if last > 0L { last * entry_size.to_int64() + 4L } else { page_bytes })
  }
  guard size > 0L && size <= 0x7FFFFFFFL else {
    raise InvalidField("extensible array data block size is out of range")
  }
  size
}

///|
fn Hdf5File::extensible_array_storage_sections(
  self : Hdf5File,
  layout : DataLayout,
  dataspace : Dataspace,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  let info = read_extensible_array_header_info(
    self.bytes,
    layout,
    offset_size,
    length_size,
    self.superblock.base_address,
  )
  let result : Array[Hdf5FreeSection] = []
  let header_content = 12 + length_size * 6 + offset_size
  metadata_add_region(
    result,
    layout.data_address,
    (header_content + 4).to_uint64(),
  )
  let undefined = heap_undefined_address(offset_size)
  if info.index_address == undefined {
    return result
  }
  let (order, grid, limit) = extensible_array_geometry(
    layout,
    dataspace,
    length_size,
    info.maximum_set,
  )
  ignore(order)
  ignore(grid)
  let config = info.config
  let first_super = 2 * array_log2(config.min_pointers)
  let levels = 1 + config.max_bits - array_log2(config.min_elements)
  let direct_count = 2 * (config.min_pointers - 1)
  let index_content = 6 +
    offset_size +
    config.index_elements * info.entry_size +
    direct_count * offset_size +
    (levels - first_super) * offset_size
  metadata_add_region(
    result,
    info.index_address,
    (index_content + 4).to_uint64(),
  )
  let index_offset = address_to_offset(
    info.index_address,
    self.superblock.base_address,
  )
  let index = Reader::at(self.bytes, index_offset)
  guard index.read_bytes(4) == b"EAIB" && index.read_u8() == b'\x00' else {
    raise InvalidField("invalid extensible array index block")
  }
  index.skip(1 + offset_size)
  index.skip(config.index_elements * info.entry_size)
  let direct : Array[UInt64] = []
  for _ in 0..<direct_count {
    direct.push(index.read_uint_le(offset_size))
  }
  let supers : Array[UInt64] = []
  for _ in first_super..<levels {
    supers.push(index.read_uint_le(offset_size))
  }
  let mut start = 0L
  let mut direct_start = 0
  for level in 0..<levels {
    if start + config.index_elements.to_int64() >= limit {
      break
    }
    let blocks = 1L << (level / 2)
    let count = config.min_elements.to_int64() << ((level + 1) / 2)
    if level < first_super {
      for block_index in 0..<blocks.to_int() {
        let address = direct[direct_start + block_index]
        if address != undefined {
          metadata_add_region(
            result,
            address,
            extensible_data_block_size(
              config,
              count,
              offset_size,
              info.entry_size,
            ).reinterpret_as_uint64(),
          )
        }
      }
      direct_start = direct_start + blocks.to_int()
      start = start + blocks * count
    } else {
      let page_size = 1L << config.page_bits
      let pages = if count > page_size { count / page_size } else { 0L }
      let bitmap_size = blocks * ((pages + 7L) / 8L)
      let super_content = 6L +
        offset_size.to_int64() +
        ((config.max_bits + 7) / 8).to_int64() +
        bitmap_size +
        blocks * offset_size.to_int64()
      guard super_content <= 0x7FFFFFFFL else {
        raise InvalidField("extensible array super block is too large")
      }
      let super_address = supers[level - first_super]
      if super_address != undefined {
        metadata_add_region(
          result,
          super_address,
          (super_content + 4L).reinterpret_as_uint64(),
        )
        let super_offset = address_to_offset(
          super_address,
          self.superblock.base_address,
        )
        let super_block = Reader::at(self.bytes, super_offset)
        guard super_block.read_bytes(4) == b"EASB" &&
          super_block.read_u8() == b'\x00' else {
          raise InvalidField("invalid extensible array super block")
        }
        super_block.skip(1 + offset_size)
        super_block.skip((config.max_bits + 7) / 8)
        super_block.skip(bitmap_size.to_int())
        for _ in 0..<blocks.to_int() {
          let address = super_block.read_uint_le(offset_size)
          if address != undefined {
            metadata_add_region(
              result,
              address,
              extensible_data_block_size(
                config,
                count,
                offset_size,
                info.entry_size,
              ).reinterpret_as_uint64(),
            )
          }
        }
      }
      start = start + blocks * count
    }
  }
  result
}

///|
fn Hdf5File::global_heap_collection_section(
  self : Hdf5File,
  address : UInt64,
) -> Hdf5FreeSection raise Hdf5Error {
  let length_size = self.superblock.length_size
  let absolute = source_address_to_offset(address, self.superblock.base_address)
  let header_size = 8 + length_size
  guard absolute <= self.superblock.end_of_file_address &&
    header_size.to_uint64() <= self.superblock.end_of_file_address - absolute else {
    raise InvalidField("global heap collection header lies outside the file")
  }
  guard absolute <= 0x7FFFFFFFUL &&
    absolute <= 0x7FFFFFFFUL - header_size.to_uint64() else {
    raise InvalidField("global heap collection header is out of range")
  }
  let header = self.metadata_source().read_at(absolute, header_size)
  let reader = Reader::new(header)
  guard reader.read_bytes(4) == b"GCOL" && reader.read_u8() == b'\x01' else {
    raise InvalidField("invalid global heap collection")
  }
  reader.skip(3)
  let size = reader.read_uint_le(length_size)
  guard size >= (8 + length_size).to_uint64() && size <= 0x7FFFFFFFUL - absolute else {
    raise InvalidField("global heap collection size is out of range")
  }
  metadata_region(address, size)
}

///|
fn metadata_add_heap_ref(refs : Array[UInt64], address : UInt64) -> Unit {
  let undefined = 0xFFFFFFFFFFFFFFFFUL
  if address != 0UL && address != undefined && !refs.contains(address) {
    refs.push(address)
  }
}

///|
fn Hdf5File::collect_value_heap_refs(
  self : Hdf5File,
  datatype : Datatype,
  payload : Bytes,
  offset : Int32,
  refs : Array[UInt64],
  depth : Int32,
) -> Unit raise Hdf5Error {
  guard depth < 16 else {
    raise UnsupportedFeature("nested global heap value is too deep")
  }
  guard offset >= 0 &&
    datatype.size >= 0 &&
    offset.to_int64() + datatype.size.to_int64() <= payload.length().to_int64() else {
    raise InvalidField("value lies outside its dataset payload")
  }
  match datatype.class {
    6 =>
      for compound_member in datatype.compound_members {
        self.collect_value_heap_refs(
          compound_member.datatype,
          payload,
          offset + compound_member.offset,
          refs,
          depth,
        )
      }
    7 =>
      if datatype.version < 4 &&
        datatype.reference_kind == 1 &&
        datatype.size >= self.superblock.offset_size + 4 {
        metadata_add_heap_ref(
          refs,
          read_uint_at(payload, offset, self.superblock.offset_size, true),
        )
      } else if datatype.version >= 4 &&
        (
          datatype.reference_kind == 2 ||
          datatype.reference_kind == 3 ||
          datatype.reference_kind == 4
        ) &&
        datatype.size == self.superblock.offset_size + 10 {
        let kind = read_uint_at(payload, offset, 1, true).to_int()
        let flags = read_uint_at(payload, offset + 1, 1, true).to_int()
        if (kind >= 3 && kind <= 4) || (kind == 2 && (flags & 1) != 0) {
          metadata_add_heap_ref(
            refs,
            read_uint_at(payload, offset + 6, self.superblock.offset_size, true),
          )
        }
      }
    9 =>
      if datatype.base_types.length() == 1 {
        let count = read_uint_at(payload, offset, 4, true)
        if count > 0UL {
          guard count <= 0x7FFFFFFFUL else {
            raise InvalidField("variable-length value is too large")
          }
          let heap_address = read_uint_at(
            payload,
            offset + 4,
            self.superblock.offset_size,
            true,
          )
          metadata_add_heap_ref(refs, heap_address)
          let base = datatype.base_types[0]
          if datatype_contains_vlen(base) || datatype_contains_reference(base) {
            guard base.size > 0 else {
              raise InvalidField("variable-length base type has zero size")
            }
            let object_index = read_uint_at(
              payload,
              offset + 4 + self.superblock.offset_size,
              4,
              true,
            )
            guard object_index <= 0x7FFFFFFFUL else {
              raise InvalidField("global heap object index is too large")
            }
            let object = self.read_reference_heap_object(
              heap_address,
              object_index.to_int(),
            )
            for index in 0..<count.to_int() {
              self.collect_value_heap_refs(
                base,
                object,
                index * base.size,
                refs,
                depth + 1,
              )
            }
          }
        }
      }
    10 =>
      if datatype.base_types.length() == 1 {
        let base = datatype.base_types[0]
        let mut count = 1L
        for dimension in datatype.array_dimensions {
          guard dimension <= 0x7FFFFFFFUL &&
            count <= 0x7FFFFFFFL / dimension.reinterpret_as_int64() else {
            raise InvalidField("array datatype element count is too large")
          }
          count = count * dimension.reinterpret_as_int64()
        }
        guard base.size > 0 else {
          raise InvalidField("array base type has zero size")
        }
        for index in 0..<count.to_int() {
          self.collect_value_heap_refs(
            base,
            payload,
            offset + index * base.size,
            refs,
            depth + 1,
          )
        }
      }
    _ => ()
  }
}

///|
fn Hdf5File::object_global_heap_refs(
  self : Hdf5File,
  header : ObjectHeader,
  refs : Array[UInt64],
) -> Unit raise Hdf5Error {
  if object_kind(header) == Dataset {
    let metadata = read_dataset_metadata(
      header,
      self.superblock.offset_size,
      self.superblock.length_size,
    )
    if datatype_contains_vlen(metadata.datatype) ||
      datatype_contains_reference(metadata.datatype) {
      let visit = fn(payload : Bytes, offset : Int32) -> Unit raise Hdf5Error {
        self.collect_value_heap_refs(
          metadata.datatype,
          payload,
          offset,
          refs,
          0,
        )
      }
      self.scan_dataset_elements(header, metadata, visit)
    }
    if datatype_contains_vlen(metadata.datatype) ||
      datatype_contains_reference(metadata.datatype) {
      let (_enabled, fill) = dataset_fill_value_info(header, metadata.datatype)
      if fill.length() > 0 {
        self.collect_value_heap_refs(metadata.datatype, fill, 0, refs, 0)
      }
    }
  }
  for attribute in self.editable_attributes(header) {
    let fields = parse_attribute_fields(
      attribute.data,
      b'\x00',
      self.superblock.length_size,
      shared_messages=Some(self.shared_messages),
    )
    if !(datatype_contains_vlen(fields.datatype) ||
      datatype_contains_reference(fields.datatype)) {
      continue
    }
    let count = fields.dataspace.element_count()
    guard count >= 0L && count <= 0x7FFFFFFFL else {
      raise InvalidField("attribute element count is too large")
    }
    for index in 0..<count.to_int() {
      self.collect_value_heap_refs(
        fields.datatype,
        fields.value_data,
        index * fields.datatype.size,
        refs,
        0,
      )
    }
  }
}

///|
/// Streams logical dataset elements through `visit` in bounded blocks.
/// Returns `false` when the layout requires a resolver-dependent or otherwise
/// unsupported generic payload path.
fn Hdf5File::stream_dataset_elements(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
  visit : (Bytes, Int32) -> Unit raise Hdf5Error,
) -> Bool raise Hdf5Error {
  let layout = metadata.layout
  if header.first(msg_external_data_files) is Some(_) {
    return false
  }
  let datatype = metadata.datatype
  guard datatype.size > 0 else { raise InvalidField("invalid datatype size") }
  let count = metadata.dataspace.element_count()
  guard count >= 0 && count <= 0x7FFFFFFFL / datatype.size.to_int64() else {
    raise InvalidField("dataset element count is too large")
  }
  match layout.layout_class {
    0 => {
      let full_size = count.to_int() * datatype.size
      guard layout.compact_data.length() >= full_size else {
        raise InvalidField("dataset storage is smaller than its declared shape")
      }
      for index in 0..<count.to_int() {
        visit(layout.compact_data, index * datatype.size)
      }
      true
    }
    1 => {
      let undefined = if self.superblock.offset_size == 8 {
        0xFFFFFFFFFFFFFFFFUL
      } else {
        (1UL << (self.superblock.offset_size * 8)) - 1UL
      }
      let full_size = count.to_int() * datatype.size
      if layout.data_address == undefined {
        if count > 0L {
          let fill = dataset_fill_value(header, datatype)
          let value = if fill.length() > 0 {
            fill
          } else {
            FixedArray::make(datatype.size, b'\x00').unsafe_reinterpret_as_bytes()
          }
          visit(value, 0)
        }
        return true
      }
      let stored_size = if layout.data_size > 0UL {
        layout.data_size
      } else {
        full_size.to_uint64()
      }
      guard stored_size >= full_size.to_uint64() else {
        raise InvalidField("dataset storage is smaller than its declared shape")
      }
      let source_offset = source_address_to_offset(
        layout.data_address,
        self.superblock.base_address,
      )
      let max_elements = 1048576 / datatype.size
      let elements_per_block = if max_elements > 0 { max_elements } else { 1 }
      let source = self.metadata_source()
      let total = count.to_int()
      let mut index = 0
      while index < total {
        let remaining = total - index
        let elements = if remaining < elements_per_block {
          remaining
        } else {
          elements_per_block
        }
        let relative = index.to_uint64() * datatype.size.to_uint64()
        guard source_offset <= 0xFFFFFFFFFFFFFFFFUL - relative else {
          raise InvalidField("contiguous dataset offset is out of range")
        }
        let block = source.read_at(
          source_offset + relative,
          elements * datatype.size,
        )
        for element in 0..<elements {
          visit(block, element * datatype.size)
        }
        index = index + elements
      }
      true
    }
    2 => self.stream_chunked_dataset_elements(header, metadata, visit)
    3 => self.stream_virtual_dataset_elements(header, metadata, visit)
    _ => false
  }
}

///|
fn Hdf5File::scan_dataset_elements(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
  visit : (Bytes, Int32) -> Unit raise Hdf5Error,
) -> Unit raise Hdf5Error {
  guard self.stream_dataset_elements(header, metadata, visit) else {
    raise UnsupportedFeature(
      "dataset liveness scan requires bounded streaming storage",
    )
  }
}

///|
/// Streams logical elements of a chunked dataset one decoded chunk at a time.
/// Returns `false` when the storage requires a resolver-dependent path.
fn Hdf5File::stream_chunked_dataset_elements(
  self : Hdf5File,
  header : ObjectHeader,
  metadata : DatasetMetadata,
  visit : (Bytes, Int32) -> Unit raise Hdf5Error,
) -> Bool raise Hdf5Error {
  let layout = metadata.layout
  if layout.layout_class != 2 ||
    header.first(msg_external_data_files) is Some(_) {
    return false
  }
  let dataspace = metadata.dataspace
  guard dataspace.kind == Simple &&
    dataspace.dimensions.length() > 0 &&
    layout.chunk_dimensions.length() == dataspace.dimensions.length() else {
    raise InvalidField("chunked dataset layout does not match its dataspace")
  }
  let datatype = metadata.datatype
  guard datatype.size > 0 else { raise InvalidField("invalid datatype size") }
  let filters = match header.first(msg_filter_pipeline) {
    Some(message) => parse_filters(message, custom_filters=self.custom_filters)
    None => []
  }
  let chunk_size = chunk_byte_size(layout.chunk_dimensions, datatype.size)
  let chunk_widths = layout.chunk_dimensions.map(width => width.to_int64())
  let chunk_elements = product(chunk_widths)
  let rank = chunk_widths.length()
  let undefined = btree_v1_undefined_address(self.superblock.offset_size)
  let source = self.metadata_source()
  let records = match self.source {
    Some(_) =>
      collect_source_raw_chunk_records(
        source,
        layout,
        dataspace,
        datatype,
        filters,
        self.superblock.offset_size,
        self.superblock.length_size,
        self.superblock.base_address,
      )
    None =>
      collect_raw_chunk_records(
        self.bytes,
        layout,
        dataspace,
        datatype,
        filters,
        self.superblock.offset_size,
        self.superblock.length_size,
        self.superblock.base_address,
      )
  }
  for record in records {
    if record.address == undefined {
      continue
    }
    guard record.offsets.length() == rank else {
      raise InvalidField("chunk record rank does not match the dataset rank")
    }
    let decoded = read_source_filtered_chunk(
      source,
      record.address,
      self.superblock.base_address,
      record.size,
      filters,
      record.mask,
      datatype.size,
      chunk_size,
    )
    for chunk_element in 0..<chunk_elements.to_int() {
      let mut remaining = chunk_element.to_int64()
      let mut axis = rank
      let mut inside = true
      while axis > 0 {
        axis = axis - 1
        let coordinate = remaining % chunk_widths[axis]
        remaining = remaining / chunk_widths[axis]
        let global = record.offsets[axis] + coordinate.reinterpret_as_uint64()
        if global >= dataspace.dimensions[axis] {
          inside = false
        }
      }
      if inside {
        visit(decoded, chunk_element * datatype.size)
      }
    }
  }
  true
}

///|
fn Hdf5File::reachable_global_heap_refs(
  self : Hdf5File,
) -> Array[UInt64] raise Hdf5Error {
  let refs : Array[UInt64] = []
  for address in self.reachable_object_addresses() {
    self.object_global_heap_refs(self.object_header_at(address), refs)
  }
  refs
}

///|
/// Releases global heap collections that were referenced by an edited object
/// but are no longer reachable from any object in the resulting image.
fn Hdf5File::release_unreferenced_object_heaps(
  self : Hdf5File,
  old_refs : Array[UInt64],
) -> Bytes raise Hdf5Error {
  if old_refs.is_empty() {
    return self.bytes
  }
  let live_refs = self.reachable_global_heap_refs() catch {
    _ => return self.bytes
  }
  let managers = self.free_space_managers() catch { _ => [] }
  let regions : Array[Hdf5FreeSection] = []
  for address in old_refs {
    if !live_refs.contains(address) {
      let section = self.global_heap_collection_section(address) catch {
        _ => continue
      }
      guard !managers.any(manager => {
        manager.sections.any(free => {
          section.address < free.address + free.size &&
          free.address < section.address + section.size
        })
      }) else {
        continue
      }
      metadata_add_region(regions, section.address, section.size)
    }
  }
  self.commit_metadata_release_bytes(regions)
}

///|
fn Hdf5File::chunk_index_storage_sections(
  self : Hdf5File,
  metadata : DatasetMetadata,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  if metadata.layout.kind() == Virtual {
    return [
      self.global_heap_collection_section(metadata.layout.virtual_heap_address),
    ]
  }
  if metadata.layout.kind() != Chunked ||
    metadata.layout.data_address == undefined_address {
    return []
  }
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  match metadata.layout.chunk_index {
    BTreeV1 => {
      let result : Array[Hdf5FreeSection] = []
      collect_v1_chunk_btree_sections(
        self.bytes,
        metadata.layout.data_address,
        -1,
        offset_size,
        length_size,
        metadata.dataspace.dimensions.length(),
        self.superblock.base_address,
        self.btree_v1_k(),
        result,
        [],
      )
      result
    }
    BTreeV2(_config) =>
      v2_btree_storage_sections(
        self.metadata_source(),
        metadata.layout.data_address,
        offset_size,
        length_size,
        self.superblock.base_address,
        [10, 11],
        "chunk v2 B-tree",
      )
    FixedArray(_page_bits) =>
      self.fixed_array_index_storage_sections(metadata.layout)
    ExtensibleArray(_config) =>
      self.extensible_array_storage_sections(
        metadata.layout,
        metadata.dataspace,
      )
    Single(_, _) | Implicit => []
  }
}

///|
fn Hdf5File::object_metadata_storage_sections(
  self : Hdf5File,
  address : UInt64,
  header : ObjectHeader,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let result = self.object_header_storage_sections(address, header)
  metadata_add_regions(result, self.dense_link_storage_sections(header))
  metadata_add_regions(result, self.dense_attribute_storage_sections(header))
  metadata_add_regions(result, self.symbol_table_storage_sections(header))
  if object_kind(header) == Dataset {
    let metadata = read_dataset_metadata(
      header,
      self.superblock.offset_size,
      self.superblock.length_size,
    )
    metadata_add_regions(result, self.chunk_index_storage_sections(metadata))
  }
  result
}

///|
fn Hdf5File::rebuilt_message_release_sections(
  self : Hdf5File,
  header : ObjectHeader,
  replaced_types : Array[Int32],
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let result : Array[Hdf5FreeSection] = []
  for message in header.find(msg_object_continuation) {
    let reader = Reader::new(message.data)
    let address = reader.read_uint_le(self.superblock.offset_size)
    let size = reader.read_uint_le(self.superblock.length_size)
    metadata_add_region(result, address, size)
  }
  if replaced_types.contains(msg_link_info) || replaced_types.contains(msg_link) {
    metadata_add_regions(
      result,
      self.metadata_merge_alignment_padding(
        self.dense_link_storage_sections(header),
      ),
    )
  }
  if replaced_types.contains(msg_attribute_info) ||
    replaced_types.contains(msg_attribute) {
    metadata_add_regions(
      result,
      self.metadata_merge_alignment_padding(
        self.dense_attribute_storage_sections(header),
      ),
    )
  }
  if replaced_types.contains(msg_symbol_table) {
    metadata_add_regions(result, self.symbol_table_storage_sections(header))
  }
  result
}

///|
fn Hdf5File::validate_metadata_release(
  self : Hdf5File,
  regions : Array[Hdf5FreeSection],
  raw : RawSpaceState,
) -> Unit raise Hdf5Error {
  space_validate_regions(regions)
  let file_size = self.bytes.length().to_uint64()
  for region in regions {
    guard region.address <= file_size &&
      region.size <= file_size - region.address else {
      raise InvalidField("metadata release lies outside the file")
    }
    self.space_read(region.address, region.size.to_int()) |> ignore
    guard !raw.all_managers.any(manager => {
      manager.sections.any(free => {
        region.address < free.address + free.size &&
        free.address < region.address + region.size
      })
    }) else {
      raise InvalidField("metadata release overlaps recorded free space")
    }
  }
}

///|
fn Hdf5File::commit_metadata_release(
  self : Hdf5File,
  output : FixedArray[Byte],
  tail : @buffer.Buffer,
  regions : Array[Hdf5FreeSection],
) -> Unit raise Hdf5Error {
  if regions.is_empty() {
    return
  }
  let info = match self.file_space_info() {
    Some(info) if supports_persisted_raw_space(info) => info
    _ => return
  }
  let raw = self.raw_space_state(info)
  self.validate_metadata_release(regions, raw)
  for region in regions {
    raw.release_metadata(region.address, region.size)
  }
  self.commit_raw_space_state(raw, output, tail)
}

///|
fn Hdf5File::commit_metadata_release_bytes(
  self : Hdf5File,
  regions : Array[Hdf5FreeSection],
) -> Bytes raise Hdf5Error {
  if regions.is_empty() {
    return self.bytes
  }
  let output = self.bytes.to_fixedarray()
  let tail = @buffer.Buffer::Buffer()
  self.commit_metadata_release(output, tail, regions)
  self.finish_appended_image(output, tail)
}

///|
/// Returns the root and every distinct object address reachable through hard
/// links. Dangling and external links contribute no object address.
fn Hdf5File::reachable_object_addresses(
  self : Hdf5File,
) -> Array[UInt64] raise Hdf5Error {
  let addresses = [self.root_address()]
  for node in self.walk() {
    if node.address != 0UL && !addresses.contains(node.address) {
      addresses.push(node.address)
    }
  }
  addresses
}

///|
/// Collects metadata extents owned by objects that were reachable in `self`
/// but are no longer reachable from `final_file`.
fn Hdf5File::unreachable_metadata_sections(
  self : Hdf5File,
  final_file : Hdf5File,
  old_addresses : Array[UInt64],
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let live = final_file.reachable_object_addresses()
  let result : Array[Hdf5FreeSection] = []
  for address in old_addresses {
    if !live.contains(address) {
      let header = self.object_header_at(address)
      metadata_add_regions(
        result,
        final_file.object_metadata_storage_sections(address, header),
      )
    }
  }
  result
}

///|
/// Adds global heap collections referenced only by objects that became
/// unreachable. A collection is retained while any reachable object or
/// attribute still refers to it.
fn Hdf5File::unreachable_global_heap_sections(
  self : Hdf5File,
  final_file : Hdf5File,
  old_addresses : Array[UInt64],
  regions : Array[Hdf5FreeSection],
) -> Unit raise Hdf5Error {
  let live_addresses = final_file.reachable_object_addresses()
  let live_refs = final_file.reachable_global_heap_refs() catch { _ => return }
  let dead_refs : Array[UInt64] = []
  for address in old_addresses {
    if !live_addresses.contains(address) {
      self.object_global_heap_refs(self.object_header_at(address), dead_refs) catch {
        _ => ()
      }
    }
  }
  for address in dead_refs {
    if !live_refs.contains(address) {
      let section = final_file.global_heap_collection_section(address) catch {
        _ => continue
      }
      metadata_add_region(regions, section.address, section.size)
    }
  }
}

///|
/// Collects every reclaimable metadata extent for objects that became
/// unreachable, including their global heap payloads when no live object shares
/// the collection.
fn Hdf5File::unreachable_storage_sections(
  self : Hdf5File,
  final_file : Hdf5File,
  old_addresses : Array[UInt64],
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let result = self.unreachable_metadata_sections(final_file, old_addresses)
  self.unreachable_global_heap_sections(final_file, old_addresses, result)
  result
}
