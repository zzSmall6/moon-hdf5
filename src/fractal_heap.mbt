///|
/// One direct block in a fractal heap's linear address space.
priv struct FractalHeapBlock {
  heap_offset : UInt64
  address : UInt64
  size : Int32
  stored_size : UInt64
  data : Bytes
  checksum_offset : Int32
}

///|
/// One record in the v2 B-tree that indexes indirectly accessed huge objects.
priv struct HugeObjectRecord {
  address : UInt64
  stored_size : UInt64
  filter_mask : UInt32
  object_size : UInt64
  id : UInt64
}

///|
/// A parsed fractal heap used by dense groups and dense attributes.
priv struct FractalHeap {
  bytes : Bytes
  source : &Hdf5Source?
  header_address : UInt64
  header_size : Int32
  offset_size : Int32
  length_size : Int32
  base_address : UInt64
  id_length : Int32
  flags : Int32
  table_width : Int32
  start_block_size : UInt64
  managed_offset_size : Int32
  managed_length_size : Int32
  block_offset_size : Int32
  max_direct_rows : Int32
  indirect_rows_base : Int32
  managed_space_size : UInt64
  huge_btree_address : UInt64
  free_space_manager : UInt64
  filter_len : Int32
  filters : Array[Filter]
  encoded_filters : Bytes
  huge_id_size : Int32
  huge_ids_direct : Bool
  blocks : Array[FractalHeapBlock]
  indirect_blocks : Array[(UInt64, Int32)]
}

///|
priv struct MetadataHeapFilters {
  filters : Array[Filter]
  encoded : Bytes
}

///|
fn MetadataHeapFilters::empty() -> MetadataHeapFilters {
  { filters: [], encoded: b"", }
}

///|
fn MetadataHeapFilters::from_heap(heap : FractalHeap) -> MetadataHeapFilters {
  { filters: heap.filters, encoded: heap.encoded_filters, }
}

///|
fn FractalHeap::read_at(
  self : FractalHeap,
  offset : UInt64,
  length : Int32,
) -> Bytes raise Hdf5Error {
  match self.source {
    Some(source) => source.read_at(offset, length)
    None => Hdf5Source::read_at(self.bytes, offset, length)
  }
}

///|
fn FractalHeap::file_offset(
  self : FractalHeap,
  address : UInt64,
) -> UInt64 raise Hdf5Error {
  match self.source {
    Some(_) => source_address_to_offset(address, self.base_address)
    None => address_to_offset(address, self.base_address).to_uint64()
  }
}

///|
fn heap_undefined_address(offset_size : Int32) -> UInt64 {
  if offset_size == 8 {
    0xFFFFFFFFFFFFFFFFUL
  } else {
    (1UL << (offset_size * 8)) - 1UL
  }
}

///|
fn heap_log2(value : UInt64, field : String) -> Int32 raise Hdf5Error {
  guard value > 0UL else { raise InvalidField(field + " is zero") }
  let mut remaining = value
  let mut bits = 0
  while remaining > 1UL {
    guard (remaining & 1UL) == 0UL else {
      raise InvalidField(field + " is not a power of two")
    }
    remaining = remaining >> 1
    bits = bits + 1
  }
  bits
}

///|
fn heap_byte_width(value : UInt64) -> Int32 {
  let mut bits = 0
  let mut remaining = value
  while remaining > 0UL {
    bits = bits + 1
    remaining = remaining >> 1
  }
  if bits == 0 {
    1
  } else {
    (bits + 7) / 8
  }
}

///|
fn FractalHeap::read_file_object(
  self : FractalHeap,
  address : UInt64,
  size : UInt64,
  label : String,
) -> Bytes raise Hdf5Error {
  guard size > 0UL && size <= 0x7FFFFFFFUL else {
    raise InvalidField("invalid " + label + " size")
  }
  let start = self.file_offset(address)
  self.read_at(start, size.to_int())
}

///|
fn FractalHeap::decode_stored_object(
  self : FractalHeap,
  data : Bytes,
  mask : UInt32,
  object_size : UInt64,
) -> Bytes raise Hdf5Error {
  guard object_size > 0UL && object_size <= 0x7FFFFFFFUL else {
    raise InvalidField("invalid fractal heap huge object size")
  }
  decode_filters(data, self.filters, mask, 0, object_size.to_int())
}

///|
fn parse_huge_btree_record(
  data : Bytes,
  node_type : Int32,
  offset_size : Int32,
  length_size : Int32,
) -> HugeObjectRecord raise Hdf5Error {
  let reader = Reader::new(data)
  let address = reader.read_uint_le(offset_size)
  let stored_size = reader.read_uint_le(length_size)
  let filter_mask = match node_type {
    2 | 4 => reader.read_u32_le()
    _ => 0U
  }
  let object_size = match node_type {
    2 | 4 => reader.read_uint_le(length_size)
    _ => stored_size
  }
  let id = match node_type {
    1 | 2 | 3 | 4 => reader.read_uint_le(length_size)
    _ => 0UL
  }
  guard reader.remaining() == 0 else {
    raise InvalidField("fractal heap huge object record has trailing bytes")
  }
  guard stored_size > 0UL &&
    stored_size <= 0x7FFFFFFFUL &&
    object_size > 0UL &&
    object_size <= 0x7FFFFFFFUL else {
    raise InvalidField("invalid fractal heap huge object record size")
  }
  { address, stored_size, filter_mask, object_size, id, }
}

///|
fn FractalHeap::huge_record(
  self : FractalHeap,
  id : UInt64,
) -> HugeObjectRecord raise Hdf5Error {
  guard self.huge_btree_address != heap_undefined_address(self.offset_size) else {
    raise InvalidField("fractal heap has no huge object B-tree")
  }
  let expected_type = if self.filter_len > 0 { 2 } else { 1 }
  let contents = match self.source {
    Some(source) =>
      read_source_v2_btree_records(
        source,
        self.huge_btree_address,
        self.offset_size,
        self.length_size,
        self.base_address,
        [expected_type],
        "fractal heap huge object v2 B-tree",
      )
    None =>
      read_v2_btree_records(
        self.bytes,
        self.huge_btree_address,
        self.offset_size,
        self.length_size,
        self.base_address,
        [expected_type],
        "fractal heap huge object v2 B-tree",
      )
  }
  for raw in contents.records {
    let record = parse_huge_btree_record(
      raw,
      contents.node_type,
      self.offset_size,
      self.length_size,
    )
    if record.id == id {
      return record
    }
  }
  raise InvalidField("fractal heap huge object ID was not found")
}

///|
fn FractalHeap::block_size_at(
  self : FractalHeap,
  index : Int32,
) -> UInt64 raise Hdf5Error {
  guard index >= 0 && self.table_width > 0 else {
    raise InvalidField("invalid fractal heap block index")
  }
  let row = index / self.table_width
  let shift = if row > 1 { row - 1 } else { 0 }
  guard shift <= 62 else {
    raise InvalidField("fractal heap block size is too large")
  }
  let size = self.start_block_size << shift
  guard size >= self.start_block_size && size <= 0x7FFFFFFFUL else {
    raise InvalidField("fractal heap block size is too large")
  }
  size
}

///|
fn FractalHeap::add_direct_block(
  self : FractalHeap,
  address : UInt64,
  block_size : UInt64,
  stored_size : UInt64,
  filter_mask : UInt32,
  depth : Int32,
) -> Unit raise Hdf5Error {
  guard depth < 64 && block_size > 0UL && block_size <= 0x7FFFFFFFUL else {
    raise InvalidField("invalid fractal heap direct block size")
  }
  let undefined = heap_undefined_address(self.offset_size)
  guard address != undefined else { return }
  for block in self.blocks {
    if block.address == address {
      return
    }
  }
  let offset = self.file_offset(address)
  let raw_size = if self.filter_len > 0 { stored_size } else { block_size }
  guard raw_size > 0UL && raw_size <= 0x7FFFFFFFUL else {
    raise InvalidField("invalid fractal heap direct block size")
  }
  let stored = self.read_at(offset, raw_size.to_int())
  let data = if self.filter_len > 0 {
    decode_filters(stored, self.filters, filter_mask, 0, block_size.to_int())
  } else {
    stored
  }
  let reader = Reader::new(data)
  guard reader.read_bytes(4) == b"FHDB" && reader.read_u8() == b'\x00' else {
    raise InvalidField("invalid fractal heap direct block")
  }
  guard reader.read_uint_le(self.offset_size) == self.header_address else {
    raise InvalidField("fractal heap direct block has the wrong header address")
  }
  let heap_offset = reader.read_var_uint_le(self.block_offset_size)
  let checksum_offset = if (self.flags & 2) != 0 {
    let offset = reader.position()
    verify_metadata_checksum_zeroed(
      data,
      0,
      block_size.to_int(),
      offset,
      "fractal heap direct block",
    )
    reader.skip(4)
    offset
  } else {
    -1
  }
  guard heap_offset <= self.managed_space_size &&
    block_size <= self.managed_space_size - heap_offset else {
    raise InvalidField("fractal heap direct block is outside managed space")
  }
  guard reader.position() <= reader.limit else {
    raise InvalidField("fractal heap direct block header is truncated")
  }
  self.blocks.push({
    heap_offset,
    address,
    size: block_size.to_int(),
    stored_size: raw_size,
    data,
    checksum_offset,
  })
}

///|
fn FractalHeap::add_indirect_block(
  self : FractalHeap,
  address : UInt64,
  nrows : Int32,
  depth : Int32,
  visited : Array[UInt64],
) -> Unit raise Hdf5Error {
  guard depth < 64 && nrows > 0 && self.table_width > 0 else {
    raise InvalidField("invalid fractal heap indirect block")
  }
  let undefined = heap_undefined_address(self.offset_size)
  guard address != undefined else { return }
  guard !visited.contains(address) else {
    raise InvalidField("fractal heap contains an indirect block cycle")
  }
  visited.push(address)
  let offset = self.file_offset(address)
  let header_size = 5 + self.offset_size + self.block_offset_size
  guard nrows <= 0x10000 / self.table_width else {
    raise InvalidField("fractal heap indirect block has too many rows")
  }
  let entries = nrows * self.table_width
  let direct_limit = self.max_direct_rows * self.table_width
  let direct_count = if entries < direct_limit { entries } else { direct_limit }
  let indirect_count = entries - direct_count
  let entry_size = self.offset_size +
    (if self.filter_len > 0 { self.length_size + 4 } else { 0 })
  let content_size = header_size +
    direct_count * entry_size +
    indirect_count * self.offset_size
  let data = source_read_checksummed(
    match self.source {
      Some(source) => source
      None => {
        let sources : Array[&Hdf5Source] = [self.bytes]
        sources[0]
      }
    },
    offset,
    content_size,
    "fractal heap indirect block",
  )
  let reader = Reader::new(data)
  guard reader.read_bytes(4) == b"FHIB" && reader.read_u8() == b'\x00' else {
    raise InvalidField("invalid fractal heap indirect block")
  }
  guard reader.read_uint_le(self.offset_size) == self.header_address else {
    raise InvalidField(
      "fractal heap indirect block has the wrong header address",
    )
  }
  let _block_offset = reader.read_var_uint_le(self.block_offset_size)
  let direct_entries : Array[(UInt64, UInt64, UInt32)] = []
  for _ in 0..<direct_count {
    let address = reader.read_uint_le(self.offset_size)
    let stored_size = if self.filter_len > 0 {
      reader.read_uint_le(self.length_size)
    } else {
      0UL
    }
    let filter_mask = if self.filter_len > 0 {
      reader.read_u32_le()
    } else {
      0U
    }
    direct_entries.push((address, stored_size, filter_mask))
  }
  let indirect_addresses : Array[UInt64] = []
  for _ in 0..<indirect_count {
    indirect_addresses.push(reader.read_uint_le(self.offset_size))
  }
  guard reader.position() == content_size else {
    raise InvalidField("fractal heap indirect block size mismatch")
  }
  reader.skip(4)
  self.indirect_blocks.push((address, content_size + 4))
  for index in 0..<direct_count {
    let block_size = self.block_size_at(index)
    let (address, stored_size, filter_mask) = direct_entries[index]
    self.add_direct_block(
      address,
      block_size,
      if self.filter_len > 0 {
        stored_size
      } else {
        block_size
      },
      filter_mask,
      depth + 1,
    )
  }
  for index in 0..<indirect_count {
    let block_size = self.block_size_at(direct_count + index)
    let child_rows = heap_log2(block_size, "fractal heap block size") -
      self.indirect_rows_base
    guard child_rows > 0 && child_rows <= 0x10000 else {
      raise InvalidField("invalid fractal heap indirect block row count")
    }
    self.add_indirect_block(
      indirect_addresses[index],
      child_rows,
      depth + 1,
      visited,
    )
  }
}

///|
fn parse_fractal_heap(
  bytes : Bytes,
  address : UInt64,
  offset_size : Int32,
  length_size : Int32,
  base_address : UInt64,
  custom_filters~ : Array[&Hdf5CustomFilter] = [],
) -> FractalHeap raise Hdf5Error {
  let sources : Array[&Hdf5Source] = [bytes]
  parse_source_fractal_heap(
    sources[0],
    address,
    offset_size,
    length_size,
    base_address,
    bytes~,
    custom_filters~,
  )
}

///|
fn parse_source_fractal_heap(
  source : &Hdf5Source,
  address : UInt64,
  offset_size : Int32,
  length_size : Int32,
  base_address : UInt64,
  bytes~ : Bytes = b"",
  custom_filters~ : Array[&Hdf5CustomFilter] = [],
) -> FractalHeap raise Hdf5Error {
  let offset = source_address_to_offset(address, base_address)
  let fixed_size = 22 + length_size * 12 + offset_size * 3
  let fixed = source.read_at(offset, fixed_size)
  let filter_info_size = Reader::at(fixed, 7).read_u16_le().to_int()
  let extra_size = if filter_info_size == 0 {
    0
  } else {
    length_size + 4 + filter_info_size
  }
  let header_bytes = source_read_checksummed(
    source,
    offset,
    fixed_size + extra_size,
    "fractal heap header",
  )
  let reader = Reader::new(header_bytes)
  guard reader.read_bytes(4) == b"FRHP" && reader.read_u8() == b'\x00' else {
    raise InvalidField("invalid fractal heap header")
  }
  let id_length = reader.read_u16_le().to_int()
  let parsed_filter_info_size = reader.read_u16_le().to_int()
  guard parsed_filter_info_size == filter_info_size else {
    raise InvalidField("fractal heap header changed during reading")
  }
  let flags = reader.read_u8().to_int()
  let max_managed_size = reader.read_u32_le().to_uint64()
  let _next_huge_id = reader.read_uint_le(length_size)
  let huge_btree_address = reader.read_uint_le(offset_size)
  let _free_space = reader.read_uint_le(length_size)
  let free_space_manager = reader.read_uint_le(offset_size)
  let managed_space_size = reader.read_uint_le(length_size)
  let _allocated_managed_space = reader.read_uint_le(length_size)
  let _next_direct_block = reader.read_uint_le(length_size)
  let _managed_objects = reader.read_uint_le(length_size)
  let _huge_object_size = reader.read_uint_le(length_size)
  let _huge_objects = reader.read_uint_le(length_size)
  let _tiny_object_size = reader.read_uint_le(length_size)
  let _tiny_objects = reader.read_uint_le(length_size)
  let table_width = reader.read_u16_le().to_int()
  let start_block_size = reader.read_uint_le(length_size)
  let max_direct_block_size = reader.read_uint_le(length_size)
  let max_heap_bits = reader.read_u16_le().to_int()
  let _starting_rows = reader.read_u16_le().to_int()
  let root_address = reader.read_uint_le(offset_size)
  let current_rows = reader.read_u16_le().to_int()
  let mut filtered_root_size = 0UL
  let mut filtered_root_mask = 0U
  let mut encoded_filters = b""
  if filter_info_size != 0 {
    filtered_root_size = reader.read_uint_le(length_size)
    filtered_root_mask = reader.read_u32_le()
    encoded_filters = reader.read_bytes(filter_info_size)
  }
  guard reader.position() == fixed_size + extra_size else {
    raise InvalidField("fractal heap header size mismatch")
  }
  reader.skip(4)
  guard id_length >= 1 && id_length <= 255 else {
    raise InvalidField("invalid fractal heap ID length")
  }
  guard (flags & 0xFC) == 0 else {
    raise InvalidField("invalid fractal heap flags")
  }
  guard table_width > 0 && (table_width & (table_width - 1)) == 0 else {
    raise InvalidField("invalid fractal heap table width")
  }
  guard max_heap_bits > 0 && max_heap_bits <= 64 else {
    raise InvalidField("invalid fractal heap maximum size")
  }
  let filters : Array[Filter] = if filter_info_size != 0 {
    parse_filters(
      {
        msg_type: msg_filter_pipeline,
        flags: b'\x00',
        data: encoded_filters,
        data_offset: -1,
        chunk_start: -1,
        checksum_offset: -1,
      },
      custom_filters~,
    )
  } else {
    []
  }
  let huge_ids_direct = if filter_info_size != 0 {
    id_length - 1 >= offset_size + length_size * 2 + 4
  } else {
    id_length - 1 >= offset_size + length_size
  }
  let huge_id_size = if huge_ids_direct {
    if filter_info_size != 0 {
      offset_size + length_size * 2
    } else {
      offset_size + length_size
    }
  } else if id_length - 1 < 8 {
    id_length - 1
  } else {
    8
  }
  let start_bits = heap_log2(
    start_block_size, "fractal heap starting block size",
  )
  let direct_bits = heap_log2(
    max_direct_block_size, "fractal heap maximum direct block size",
  )
  guard direct_bits >= start_bits else {
    raise InvalidField("fractal heap direct block size is too small")
  }
  let offset_bits = (max_heap_bits + 7) / 8
  let managed_length_size = heap_byte_width(
    if max_direct_block_size < max_managed_size {
      max_direct_block_size
    } else {
      max_managed_size
    },
  )
  let table_bits = heap_log2(
    table_width.to_uint64(),
    "fractal heap table width",
  )
  let heap : FractalHeap = {
    bytes,
    source: Some(source),
    header_address: address,
    header_size: fixed_size + extra_size,
    offset_size,
    length_size,
    base_address,
    id_length,
    flags,
    table_width,
    start_block_size,
    managed_offset_size: offset_bits,
    managed_length_size,
    block_offset_size: offset_bits,
    max_direct_rows: direct_bits - start_bits + 2,
    indirect_rows_base: table_bits + start_bits - 1,
    managed_space_size,
    huge_btree_address,
    free_space_manager,
    filter_len: filter_info_size,
    filters,
    encoded_filters,
    huge_id_size,
    huge_ids_direct,
    blocks: [],
    indirect_blocks: [],
  }
  let undefined = heap_undefined_address(offset_size)
  if root_address != undefined {
    if current_rows == 0 {
      heap.add_direct_block(
        root_address,
        start_block_size,
        if filter_info_size != 0 {
          filtered_root_size
        } else {
          start_block_size
        },
        filtered_root_mask,
        0,
      )
    } else {
      heap.add_indirect_block(root_address, current_rows, 0, [])
    }
  }
  heap
}

///|
/// Returns every metadata extent owned by a fractal heap, including its header,
/// direct/indirect blocks, huge-object B-tree and supported huge object data.
fn fractal_heap_storage_sections(
  source : &Hdf5Source,
  address : UInt64,
  offset_size : Int32,
  length_size : Int32,
  base_address : UInt64,
  custom_filters~ : Array[&Hdf5CustomFilter] = [],
  include_free_space_manager~ : Bool = true,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let heap = parse_source_fractal_heap(
    source,
    address,
    offset_size,
    length_size,
    base_address,
    custom_filters~,
  )
  fractal_heap_storage_sections_from_heap(
    source,
    heap,
    offset_size,
    length_size,
    base_address,
    include_free_space_manager~,
  )
}

///|
/// Returns every metadata extent owned by an already parsed fractal heap.
fn fractal_heap_storage_sections_from_heap(
  source : &Hdf5Source,
  heap : FractalHeap,
  offset_size : Int32,
  length_size : Int32,
  base_address : UInt64,
  include_free_space_manager~ : Bool = true,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let result : Array[Hdf5FreeSection] = [
    {
      address: heap.header_address,
      size: (heap.header_size + metadata_checksum_size).to_uint64(),
      section_type: 0,
    },
  ]
  if include_free_space_manager &&
    heap.free_space_manager != heap_undefined_address(offset_size) {
    let free_space = parse_source_free_space_manager_header(
      source,
      heap.free_space_manager,
      offset_size,
      length_size,
      base_address,
      0,
    )
    result.push({
      address: free_space.address,
      size: free_space_manager_header_size(offset_size, length_size).to_uint64(),
      section_type: 0,
    })
    if free_space.serialized_sections > 0UL {
      verify_free_space_section_image(
        source,
        free_space,
        offset_size,
        base_address,
        0UL,
        heap.managed_space_size,
        fractal_heap_offset_size=Some(heap.managed_offset_size),
      )
      |> ignore
      result.push({
        address: free_space.section_address,
        size: free_space.allocated_size,
        section_type: 0,
      })
    }
  }
  for block in heap.blocks {
    result.push({
      address: block.address,
      size: block.stored_size,
      section_type: 0,
    })
  }
  for block in heap.indirect_blocks {
    result.push({
      address: block.0,
      size: block.1.to_uint64(),
      section_type: 0,
    })
  }
  let undefined = heap_undefined_address(offset_size)
  if heap.huge_btree_address != undefined {
    let nodes : Array[(UInt64, Int32)] = []
    let records = read_source_v2_btree_records(
      source,
      heap.huge_btree_address,
      offset_size,
      length_size,
      base_address,
      [1, 2, 3, 4],
      "fractal heap huge object v2 B-tree",
      nodes=Some(nodes),
    )
    result.push({
      address: heap.huge_btree_address,
      size: (18 + offset_size + length_size + 4).to_uint64(),
      section_type: 0,
    })
    for node in nodes {
      result.push({
        address: node.0,
        size: node.1.to_uint64(),
        section_type: 0,
      })
    }
    for raw in records.records {
      let record = parse_huge_btree_record(
        raw,
        records.node_type,
        offset_size,
        length_size,
      )
      result.push({
        address: record.address,
        size: record.stored_size,
        section_type: 0,
      })
    }
  }
  result
}

///|
fn FractalHeap::find_block(
  self : FractalHeap,
  offset : UInt64,
) -> FractalHeapBlock? {
  for block in self.blocks {
    if offset >= block.heap_offset &&
      offset < block.heap_offset + block.size.to_uint64() {
      return Some(block)
    }
  }
  None
}

///|
fn FractalHeap::get_data(
  self : FractalHeap,
  heap_id : Bytes,
) -> Bytes raise Hdf5Error {
  guard heap_id.length() >= self.id_length else {
    raise InvalidField("fractal heap ID is truncated")
  }
  let first = heap_id.unsafe_get(0).to_int()
  let version = first >> 6
  guard version == 0 else {
    raise UnsupportedFeature("unsupported fractal heap ID version")
  }
  let id_type = (first >> 4) & 3
  let reader = Reader::new(heap_id)
  reader.skip(1)
  match id_type {
    0 => {
      let offset = reader.read_var_uint_le(self.managed_offset_size)
      let size = reader.read_var_uint_le(self.managed_length_size)
      guard size > 0UL && size <= 0x7FFFFFFFUL else {
        raise InvalidField("invalid fractal heap object size")
      }
      let block = match self.find_block(offset) {
        Some(block) => block
        None =>
          raise InvalidField("fractal heap object offset is outside blocks")
      }
      let relative = offset - block.heap_offset
      guard relative + size <= block.size.to_uint64() else {
        raise InvalidField("fractal heap object extends past its direct block")
      }
      let start = relative.to_int()
      guard start >= 0 && start + size.to_int() <= block.data.length() else {
        raise UnexpectedEof(start.to_int64())
      }
      block.data.get_view(start~, end=start + size.to_int()).unwrap().to_owned()
    }
    1 =>
      if self.huge_ids_direct {
        let address = reader.read_uint_le(self.offset_size)
        if self.filter_len > 0 {
          let stored_size = reader.read_uint_le(self.length_size)
          let filter_mask = reader.read_u32_le()
          let object_size = reader.read_uint_le(self.length_size)
          let stored = self.read_file_object(
            address, stored_size, "fractal heap huge object",
          )
          self.decode_stored_object(stored, filter_mask, object_size)
        } else {
          let size = reader.read_uint_le(self.length_size)
          self.read_file_object(address, size, "fractal heap huge object")
        }
      } else {
        guard self.huge_id_size > 0 && reader.remaining() >= self.huge_id_size else {
          raise InvalidField("fractal heap huge object ID is truncated")
        }
        let id = reader.read_var_uint_le(self.huge_id_size)
        let record = self.huge_record(id)
        let stored = self.read_file_object(
          record.address,
          record.stored_size,
          "fractal heap huge object",
        )
        if self.filter_len > 0 {
          self.decode_stored_object(
            stored,
            record.filter_mask,
            record.object_size,
          )
        } else {
          stored
        }
      }
    3 => raise InvalidField("invalid fractal heap ID type")
    2 => {
      let extended = self.id_length > 18
      let encoded = if extended {
        guard self.id_length >= 2 else {
          raise InvalidField("fractal heap tiny ID is truncated")
        }
        ((first & 0x0F) << 8) | heap_id.unsafe_get(1).to_int()
      } else {
        first & 0x0F
      }
      let size = encoded + 1
      let start = if extended { 2 } else { 1 }
      guard start + size <= self.id_length else {
        raise InvalidField("fractal heap tiny object exceeds its ID")
      }
      heap_id.get_view(start~, end=start + size).unwrap().to_owned()
    }
    _ => raise InvalidField("invalid fractal heap ID type")
  }
}

///|
fn patch_heap_output_bytes(
  output : FixedArray[Byte],
  offset : Int32,
  payload : Bytes,
) -> Unit raise Hdf5Error {
  guard offset >= 0 &&
    payload.length() >= 0 &&
    offset.to_int64() + payload.length().to_int64() <=
    output.length().to_int64() else {
    raise UnexpectedEof(offset.to_int64())
  }
  for index in 0..<payload.length() {
    output[offset + index] = payload[index]
  }
}

///|
fn FractalHeap::patch_data(
  self : FractalHeap,
  heap_id : Bytes,
  relative_offset : Int32,
  payload : Bytes,
  output : FixedArray[Byte],
) -> Unit raise Hdf5Error {
  guard relative_offset >= 0 && payload.length() >= 0 else {
    raise InvalidArgument("invalid fractal heap patch range")
  }
  guard heap_id.length() >= self.id_length else {
    raise InvalidField("fractal heap ID is truncated")
  }
  let first = heap_id.unsafe_get(0).to_int()
  let version = first >> 6
  guard version == 0 else {
    raise UnsupportedFeature("unsupported fractal heap ID version")
  }
  let id_type = (first >> 4) & 3
  let reader = Reader::new(heap_id)
  reader.skip(1)
  match id_type {
    0 => {
      let object_offset = reader.read_var_uint_le(self.managed_offset_size)
      let object_size = reader.read_var_uint_le(self.managed_length_size)
      guard object_size > 0UL && object_size <= 0x7FFFFFFFUL else {
        raise InvalidField("invalid fractal heap object size")
      }
      guard relative_offset.to_uint64() + payload.length().to_uint64() <=
        object_size else {
        raise InvalidArgument("fractal heap patch exceeds the object")
      }
      guard self.filter_len == 0 else {
        raise UnsupportedFeature(
          "filtered fractal heap blocks cannot be patched",
        )
      }
      let block = match self.find_block(object_offset) {
        Some(block) => block
        None =>
          raise InvalidField("fractal heap object offset is outside blocks")
      }
      let relative = object_offset - block.heap_offset
      guard relative + object_size <= block.size.to_uint64() else {
        raise InvalidField("fractal heap object extends past its direct block")
      }
      let block_offset = self.file_offset(block.address)
      guard block_offset <= 0x7FFFFFFFUL else {
        raise InvalidField("fractal heap direct block address is out of range")
      }
      let start = block_offset.to_int() + relative.to_int() + relative_offset
      patch_heap_output_bytes(output, start, payload)
      if block.checksum_offset >= 0 {
        patch_metadata_checksum_zeroed_in_place(
          output,
          block_offset.to_int(),
          block.size,
          block_offset.to_int() + block.checksum_offset,
        )
      }
    }
    1 => {
      guard self.filter_len == 0 else {
        raise UnsupportedFeature(
          "filtered fractal heap huge objects cannot be patched",
        )
      }
      if self.huge_ids_direct {
        let address = reader.read_uint_le(self.offset_size)
        let object_size = reader.read_uint_le(self.length_size)
        guard object_size > 0UL && object_size <= 0x7FFFFFFFUL else {
          raise InvalidField("invalid fractal heap huge object size")
        }
        guard relative_offset.to_uint64() + payload.length().to_uint64() <=
          object_size else {
          raise InvalidArgument("fractal heap patch exceeds the huge object")
        }
        let offset = self.file_offset(address)
        guard offset <= 0x7FFFFFFFUL else {
          raise InvalidField("fractal heap huge object address is out of range")
        }
        patch_heap_output_bytes(
          output,
          offset.to_int() + relative_offset,
          payload,
        )
      } else {
        guard self.huge_id_size > 0 && reader.remaining() >= self.huge_id_size else {
          raise InvalidField("fractal heap huge object ID is truncated")
        }
        let id = reader.read_var_uint_le(self.huge_id_size)
        let record = self.huge_record(id)
        guard record.object_size == record.stored_size else {
          raise UnsupportedFeature(
            "filtered fractal heap huge objects cannot be patched",
          )
        }
        guard relative_offset.to_uint64() + payload.length().to_uint64() <=
          record.object_size else {
          raise InvalidArgument("fractal heap patch exceeds the huge object")
        }
        let offset = self.file_offset(record.address)
        guard offset <= 0x7FFFFFFFUL else {
          raise InvalidField("fractal heap huge object address is out of range")
        }
        patch_heap_output_bytes(
          output,
          offset.to_int() + relative_offset,
          payload,
        )
      }
    }
    2 => raise UnsupportedFeature("tiny fractal heap objects cannot be patched")
    _ => raise InvalidField("invalid fractal heap ID type")
  }
}
