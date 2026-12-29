///|
let sohm_known_message_types : Int32 = (1 << 0) |
  (1 << 1) |
  (1 << 3) |
  (1 << 5) |
  (1 << 11) |
  (1 << 12)

///|
priv struct SharedMessageTableEntry {
  index_type : Int32
  message_types : Int32
  minimum_size : UInt32
  list_max : Int32
  btree_min : Int32
  message_count : Int32
  index_address : UInt64
  heap_address : UInt64
}

///|
priv struct SharedMessageTableState {
  address : UInt64
  size : Int32
  entries : Array[SharedMessageTableEntry]
}

///|
priv struct SharedMessageInObjectHeader {
  address : UInt64
}

///|
priv struct SharedMessageIndexStorage {
  sections : Array[Hdf5FreeSection]
  heap : FractalHeap?
  heap_ids : Array[Bytes]
  in_oh_targets : Array[SharedMessageInObjectHeader]
}

///|
priv struct SharedMessageScanState {
  table : SharedMessageTableState
  storages : Array[SharedMessageIndexStorage]
  refs : Array[Bool]
  heaps : Array[FractalHeap?]
  visited : Array[UInt64]
  headers : Array[UInt64]
}

///|
priv struct SharedMessageReclamation {
  table_address : UInt64
  table_bytes : Bytes
  regions : Array[Hdf5FreeSection]
}

///|
priv enum SharedMessageRecordLocation {
  InHeap(Bytes)
  InObjectHeader(SharedMessageInObjectHeader)
}

///|
fn Hdf5File::parse_shared_message_table_state(
  self : Hdf5File,
) -> SharedMessageTableState? raise Hdf5Error {
  guard self.source is None else { return None }
  let superblock = self.superblock
  let undefined = heap_undefined_address(superblock.offset_size)
  if superblock.version < 2 ||
    superblock.superblock_extension_address == undefined {
    return None
  }
  let extension = parse_object_header(
    self.bytes,
    superblock.superblock_extension_address,
    superblock.offset_size,
    superblock.length_size,
    superblock.base_address,
  )
  let messages = extension.find(msg_shared_message_table)
  if messages.is_empty() {
    return None
  }
  guard messages.length() == 1 else {
    raise InvalidField("duplicate shared-message table message")
  }
  let message = messages[0]
  guard (message.flags.to_int() & shared_message_flag) == 0 else {
    raise UnsupportedFeature("shared message table itself is shared")
  }
  let reader = Reader::new(message.data)
  guard reader.read_u8() == b'\x00' else {
    raise UnsupportedFeature("unsupported shared-message table version")
  }
  let table_address = reader.read_uint_le(superblock.offset_size)
  let index_count = reader.read_u8().to_int()
  guard table_address != undefined && index_count >= 1 && index_count <= 8 else {
    raise InvalidField("invalid shared-message table address or index count")
  }
  let entry_size = 14 + superblock.offset_size * 2
  let table_content_size = 4 + index_count * entry_size
  guard table_content_size <= 0x7FFFFFFF - metadata_checksum_size else {
    raise InvalidField("shared-message table is too large")
  }
  let table_absolute = source_address_to_offset(
    table_address,
    superblock.base_address,
  )
  guard table_absolute >= superblock.superblock_end.to_uint64() else {
    raise InvalidField("shared-message table overlaps the superblock")
  }
  let table = shared_message_read_checksummed(
    self.bytes,
    None,
    table_address,
    table_content_size,
    superblock.offset_size,
    superblock.base_address,
    "shared-message table",
  )
  let table_reader = Reader::new(table)
  guard table_reader.read_bytes(4) == b"SMTB" else {
    raise InvalidField("invalid shared-message table signature")
  }
  let entries : Array[SharedMessageTableEntry] = []
  for _index in 0..<index_count {
    guard table_reader.read_u8() == b'\x00' else {
      raise UnsupportedFeature("unsupported shared-message index version")
    }
    let index_type = table_reader.read_u8().to_int()
    guard index_type == 0 || index_type == 1 else {
      raise InvalidField("invalid shared-message index type")
    }
    let message_types = table_reader.read_u16_le().to_int()
    let minimum_size = table_reader.read_u32_le()
    let list_max = table_reader.read_u16_le().to_int()
    let btree_min = table_reader.read_u16_le().to_int()
    let message_count = table_reader.read_u16_le().to_int()
    let index_address = table_reader.read_uint_le(superblock.offset_size)
    let heap_address = table_reader.read_uint_le(superblock.offset_size)
    entries.push({
      index_type,
      message_types,
      minimum_size,
      list_max,
      btree_min,
      message_count,
      index_address,
      heap_address,
    })
  }
  guard table_reader.remaining() == metadata_checksum_size else {
    raise InvalidField("shared-message table size mismatch")
  }
  Some({
    address: table_address,
    size: table_content_size + metadata_checksum_size,
    entries,
  })
}

///|
fn validate_shared_message_table_state(
  table : SharedMessageTableState,
  offset_size : Int32,
) -> Unit raise Hdf5Error {
  let undefined = heap_undefined_address(offset_size)
  let mut seen_types = 0
  for entry in table.entries {
    guard entry.message_types != 0 &&
      (entry.message_types & sohm_known_message_types) == entry.message_types else {
      raise UnsupportedFeature(
        "shared-message table contains unknown message types",
      )
    }
    guard (seen_types & entry.message_types) == 0 else {
      raise InvalidField("shared-message indexes overlap message types")
    }
    seen_types = seen_types | entry.message_types
    guard entry.list_max + 1 >= entry.btree_min else {
      raise InvalidField("invalid shared-message phase-change thresholds")
    }
    if entry.index_type == 0 && entry.message_count > 0 {
      guard entry.list_max > 0 && entry.message_count <= entry.list_max else {
        raise InvalidField("invalid shared-message list dimensions")
      }
    }
    if entry.message_count == 0 {
      guard entry.index_address == undefined && entry.heap_address == undefined else {
        raise InvalidField("empty shared-message index still owns storage")
      }
    } else {
      guard entry.index_address != undefined && entry.heap_address != undefined else {
        raise InvalidField("shared-message index is missing storage")
      }
    }
  }
}

///|
fn shared_message_index_for_type(
  entries : Array[SharedMessageTableEntry],
  msg_type : Int32,
) -> Int32 raise Hdf5Error {
  let flag = match shared_message_type_flag(msg_type) {
    Some(flag) => flag
    None =>
      raise UnsupportedFeature(
        "cannot track sharing for object header message type " +
        msg_type.to_string(),
      )
  }
  let mut found = -1
  for index in 0..<entries.length() {
    if (entries[index].message_types & flag) != 0 {
      guard found < 0 else {
        raise InvalidField("multiple shared-message indexes cover one type")
      }
      found = index
    }
  }
  guard found >= 0 else {
    raise UnsupportedFeature("shared message has no matching SOHM index")
  }
  found
}

///|
fn Hdf5File::decode_shared_message_record(
  self : Hdf5File,
  record : Bytes,
  offset : Int32,
  entry : SharedMessageTableEntry,
  heap : FractalHeap,
) -> SharedMessageRecordLocation raise Hdf5Error {
  guard offset >= 0 && offset + 17 <= record.length() else {
    raise InvalidField("shared-message index record is truncated")
  }
  let location = record.unsafe_get(offset).to_int()
  if location == 0 {
    let references = Reader::at(record, offset + 5).read_u32_le()
    guard references > 0U else {
      raise InvalidField("shared-message heap record has zero references")
    }
    let heap_id = Reader::at(record, offset + 9).read_bytes(
      shared_message_heap_id_size,
    )
    heap.get_data(heap_id) |> ignore
    return InHeap(heap_id)
  }
  guard location == 1 else {
    raise InvalidField("invalid shared-message record location")
  }
  guard record.unsafe_get(offset + 5) == b'\x00' else {
    raise InvalidField("shared-message object-header record has reserved flags")
  }
  let msg_type_id = record.unsafe_get(offset + 6).to_int()
  let type_flag = match shared_message_type_flag(msg_type_id) {
    Some(flag) => flag
    None =>
      raise InvalidField("shared-message object-header record has invalid type")
  }
  guard (entry.message_types & type_flag) != 0 else {
    raise InvalidField("shared-message record type does not match its index")
  }
  let _creation_index = Reader::at(record, offset + 7).read_u16_le()
  let offset_size = self.superblock.offset_size
  let oh_address = Reader::at(record, offset + 9).read_uint_le(offset_size)
  guard oh_address != heap_undefined_address(offset_size) && oh_address != 0UL else {
    raise InvalidField(
      "shared-message record has an invalid object header address",
    )
  }
  let absolute = source_address_to_offset(
    oh_address,
    self.superblock.base_address,
  )
  guard absolute < self.bytes.length().to_uint64() else {
    raise InvalidField("shared-message object header lies outside the file")
  }
  let header = parse_object_header(
    self.bytes,
    oh_address,
    offset_size,
    self.superblock.length_size,
    self.superblock.base_address,
  )
  guard header.messages.any(message => {
    message.msg_type == msg_type_id &&
    (message.flags.to_int() & shared_message_flag) == 0
  }) else {
    raise InvalidField(
      "shared-message object-header target is missing its message",
    )
  }
  InObjectHeader({ address: oh_address, })
}

///|
fn Hdf5File::sohm_list_bytes(
  self : Hdf5File,
  entry : SharedMessageTableEntry,
) -> (Bytes, Int32) raise Hdf5Error {
  guard entry.index_type == 0 &&
    entry.list_max > 0 &&
    entry.message_count > 0 &&
    entry.message_count <= entry.list_max else {
    raise InvalidField("invalid SOHM list index dimensions")
  }
  let list_size = 8 + 17 * entry.list_max
  guard list_size > 0 && list_size <= 0x7FFFFFFF - metadata_checksum_size else {
    raise InvalidField("SOHM list index is too large")
  }
  let bytes = self.space_read(entry.index_address, list_size)
  guard bytes.length() == list_size else {
    raise InvalidField("SOHM list index is truncated")
  }
  guard Reader::new(bytes).read_bytes(4) == b"SMLI" else {
    raise InvalidField("invalid SOHM list signature")
  }
  let used_content = 4 + 17 * entry.message_count
  verify_metadata_checksum(bytes, 0, used_content, "SOHM list index")
  for index in (used_content + metadata_checksum_size)..<list_size {
    guard bytes.unsafe_get(index) == b'\x00' else {
      raise InvalidField("SOHM list index has nonzero tail bytes")
    }
  }
  (bytes, list_size)
}

///|
fn Hdf5File::sohm_btree_records(
  self : Hdf5File,
  entry : SharedMessageTableEntry,
) -> (Array[Bytes], Array[(UInt64, Int32)]) raise Hdf5Error {
  guard entry.index_type == 1 && entry.message_count > 0 else {
    raise InvalidField("invalid SOHM B-tree index dimensions")
  }
  let nodes : Array[(UInt64, Int32)] = []
  let contents = read_source_v2_btree_records(
    self.metadata_source(),
    entry.index_address,
    self.superblock.offset_size,
    self.superblock.length_size,
    self.superblock.base_address,
    [7],
    "SOHM v2 B-tree",
    nodes=Some(nodes),
  )
  guard contents.node_type == 7 &&
    contents.record_size == 17 &&
    contents.records.length() == entry.message_count else {
    raise InvalidField("SOHM v2 B-tree record count does not match its header")
  }
  (contents.records, nodes)
}

///|
fn Hdf5File::decode_shared_message_records(
  self : Hdf5File,
  records : Array[Bytes],
  entry : SharedMessageTableEntry,
  heap : FractalHeap,
) -> (Array[Bytes], Array[SharedMessageInObjectHeader]) raise Hdf5Error {
  let heap_ids : Array[Bytes] = []
  let in_oh_targets : Array[SharedMessageInObjectHeader] = []
  for record in records {
    guard record.length() == 17 else {
      raise InvalidField("shared-message index record has an invalid size")
    }
    match self.decode_shared_message_record(record, 0, entry, heap) {
      InHeap(heap_id) => {
        guard !heap_ids.contains(heap_id) else {
          raise InvalidField("shared-message index repeats a heap record")
        }
        heap_ids.push(heap_id)
      }
      InObjectHeader(target) => in_oh_targets.push(target)
    }
  }
  (heap_ids, in_oh_targets)
}

///|
fn Hdf5File::sohm_list_storage(
  self : Hdf5File,
  entry : SharedMessageTableEntry,
  heap : FractalHeap,
) -> SharedMessageIndexStorage raise Hdf5Error {
  let (bytes, list_size) = self.sohm_list_bytes(entry)
  let records : Array[Bytes] = []
  for index in 0..<entry.message_count {
    let record_offset = 4 + index * 17
    records.push(Reader::at(bytes, record_offset).read_bytes(17))
  }
  let (heap_ids, in_oh_targets) = self.decode_shared_message_records(
    records, entry, heap,
  )
  let sections : Array[Hdf5FreeSection] = [
    metadata_region(entry.index_address, list_size.to_uint64()),
  ]
  { sections, heap: Some(heap), heap_ids, in_oh_targets, }
}

///|
fn Hdf5File::sohm_btree_storage(
  self : Hdf5File,
  entry : SharedMessageTableEntry,
  heap : FractalHeap,
) -> SharedMessageIndexStorage raise Hdf5Error {
  let (records, nodes) = self.sohm_btree_records(entry)
  let (heap_ids, in_oh_targets) = self.decode_shared_message_records(
    records, entry, heap,
  )
  let sections : Array[Hdf5FreeSection] = []
  let header_size = 18 +
    self.superblock.offset_size +
    self.superblock.length_size +
    metadata_checksum_size
  metadata_add_region(sections, entry.index_address, header_size.to_uint64())
  for node in nodes {
    metadata_add_region(sections, node.0, node.1.to_uint64())
  }
  { sections, heap: Some(heap), heap_ids, in_oh_targets, }
}

///|
fn Hdf5File::sohm_index_storage(
  self : Hdf5File,
  entry : SharedMessageTableEntry,
) -> SharedMessageIndexStorage raise Hdf5Error {
  let heap = parse_source_fractal_heap(
    self.metadata_source(),
    entry.heap_address,
    self.superblock.offset_size,
    self.superblock.length_size,
    self.superblock.base_address,
    custom_filters=self.custom_filters,
  )
  guard heap.id_length == shared_message_heap_id_size else {
    raise InvalidField("SOHM fractal heap has an unexpected ID length")
  }
  let heap_sections = fractal_heap_storage_sections_from_heap(
    self.metadata_source(),
    heap,
    self.superblock.offset_size,
    self.superblock.length_size,
    self.superblock.base_address,
  )
  let index = if entry.index_type == 0 {
    self.sohm_list_storage(entry, heap)
  } else {
    self.sohm_btree_storage(entry, heap)
  }
  let sections = index.sections.copy()
  metadata_add_regions(sections, heap_sections)
  {
    sections,
    heap: index.heap,
    heap_ids: index.heap_ids,
    in_oh_targets: index.in_oh_targets,
  }
}

///|
fn Hdf5File::sohm_mark_live_reference(
  self : Hdf5File,
  state : SharedMessageScanState,
  msg_type : Int32,
  heap_id : Bytes,
) -> Unit raise Hdf5Error {
  guard heap_id.length() == shared_message_heap_id_size else {
    raise InvalidField("shared-message heap ID has an invalid size")
  }
  let index = shared_message_index_for_type(state.table.entries, msg_type)
  let entry = state.table.entries[index]
  guard entry.message_count > 0 &&
    entry.heap_address != heap_undefined_address(self.superblock.offset_size) else {
    raise InvalidField("shared message references an empty SOHM index")
  }
  guard state.storages[index].heap_ids.contains(heap_id) else {
    raise InvalidField(
      "shared-message heap ID is not present in its SOHM index",
    )
  }
  state.refs[index] = true
}

///|
fn Hdf5File::sohm_resolve_heap_id(
  self : Hdf5File,
  state : SharedMessageScanState,
  msg_type : Int32,
  heap_id : Bytes,
) -> Bytes raise Hdf5Error {
  guard heap_id.length() == shared_message_heap_id_size else {
    raise InvalidField("shared-message heap ID has an invalid size")
  }
  let index = shared_message_index_for_type(state.table.entries, msg_type)
  let entry = state.table.entries[index]
  guard entry.heap_address !=
    heap_undefined_address(self.superblock.offset_size) else {
    raise InvalidField("shared-message index has no fractal heap")
  }
  let heap = match state.heaps[index] {
    Some(heap) => heap
    None => {
      let parsed = parse_fractal_heap(
        self.bytes,
        entry.heap_address,
        self.superblock.offset_size,
        self.superblock.length_size,
        self.superblock.base_address,
        custom_filters=self.custom_filters,
      )
      guard parsed.id_length == shared_message_heap_id_size else {
        raise InvalidField("SOHM fractal heap has an unexpected ID length")
      }
      state.heaps[index] = Some(parsed)
      parsed
    }
  }
  heap.get_data(heap_id)
}

///|
fn Hdf5File::scan_sohm_attribute_payload(
  self : Hdf5File,
  payload : Bytes,
  state : SharedMessageScanState,
  depth : Int32,
) -> Unit raise Hdf5Error {
  guard depth < 128 else {
    raise InvalidField("shared-message attribute nesting is too deep")
  }
  let reader = Reader::new(payload)
  let version = reader.read_u8().to_int()
  guard version >= 1 && version <= 3 else {
    raise UnsupportedFeature("unsupported attribute message version")
  }
  if version == 1 {
    return
  }
  let flags = reader.read_u8().to_int()
  guard (flags & 0xFC) == 0 else {
    raise InvalidField("attribute message has unknown sharing flags")
  }
  let name_size = reader.read_u16_le().to_int()
  let datatype_size = reader.read_u16_le().to_int()
  let dataspace_size = reader.read_u16_le().to_int()
  if version >= 3 {
    let _encoding = reader.read_u8()
  }
  reader.skip(name_size)
  let datatype_data = reader.read_bytes(datatype_size)
  let dataspace_data = reader.read_bytes(dataspace_size)
  if (flags & 0x01) != 0 {
    self.scan_sohm_shared_wrapper(datatype_data, msg_datatype, state, depth + 1)
  }
  if (flags & 0x02) != 0 {
    self.scan_sohm_shared_wrapper(
      dataspace_data,
      msg_dataspace,
      state,
      depth + 1,
    )
  }
}

///|
fn Hdf5File::scan_sohm_dense_attributes(
  self : Hdf5File,
  message : HeaderMessage,
  state : SharedMessageScanState,
  depth : Int32,
) -> Unit raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  let undefined = heap_undefined_address(offset_size)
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
    return
  }
  let indices : Array[UInt64] = []
  if name_index != undefined {
    indices.push(name_index)
  }
  if order_index != undefined && !indices.contains(order_index) {
    indices.push(order_index)
  }
  guard !indices.is_empty() else {
    raise InvalidField("dense attributes have no name or order index")
  }
  let heap = parse_fractal_heap(
    self.bytes,
    heap_address,
    offset_size,
    self.superblock.length_size,
    self.superblock.base_address,
    custom_filters=self.custom_filters,
  )
  for index_address in indices {
    let records = read_metadata_btree_records(
      self.bytes,
      index_address,
      offset_size,
      self.superblock.length_size,
      self.superblock.base_address,
      [8, 9],
    )
    for record in records {
      if (record.flags.to_int() & shared_message_flag) != 0 {
        self.sohm_mark_live_reference(state, msg_attribute, record.heap_id)
        let payload = self.sohm_resolve_heap_id(
          state,
          msg_attribute,
          record.heap_id,
        )
        self.scan_sohm_attribute_payload(payload, state, depth + 1)
      } else {
        let payload = heap.get_data(record.heap_id)
        self.scan_sohm_attribute_payload(payload, state, depth + 1)
      }
    }
  }
}

///|
fn Hdf5File::scan_sohm_shared_wrapper(
  self : Hdf5File,
  payload : Bytes,
  msg_type : Int32,
  state : SharedMessageScanState,
  depth : Int32,
) -> Unit raise Hdf5Error {
  guard depth < 128 else {
    raise InvalidField("shared-message nesting is too deep")
  }
  let offset_size = self.superblock.offset_size
  let undefined = heap_undefined_address(offset_size)
  let reader = Reader::new(payload)
  let version = reader.read_u8().to_int()
  guard version >= 1 && version <= 3 else {
    raise UnsupportedFeature("unsupported shared-message encoding version")
  }
  let encoded_type = reader.read_u8().to_int()
  if version == 1 {
    reader.skip(6)
    let _local_heap_address = reader.read_uint_le(self.superblock.length_size)
    let address = reader.read_uint_le(offset_size)
    guard reader.remaining() == 0 && address != undefined && address != 0UL else {
      raise InvalidField("invalid version-1 committed shared address")
    }
    self.scan_sohm_raw_object_header(address, state, depth + 1)
    return
  }
  if version == 2 && encoded_type != 2 {
    raise UnsupportedFeature("unsupported version-2 shared-message type")
  }
  if version == 3 && encoded_type == 1 {
    let heap_id = reader.read_bytes(shared_message_heap_id_size)
    guard reader.remaining() == 0 else {
      raise InvalidField("shared-message heap ID has trailing bytes")
    }
    self.sohm_mark_live_reference(state, msg_type, heap_id)
    if msg_type == msg_attribute {
      let resolved = self.sohm_resolve_heap_id(state, msg_attribute, heap_id)
      self.scan_sohm_attribute_payload(resolved, state, depth + 1)
    }
    return
  }
  guard encoded_type == 2 else {
    raise UnsupportedFeature("unsupported shared-message storage type")
  }
  let address = reader.read_uint_le(offset_size)
  guard reader.remaining() == 0 && address != undefined && address != 0UL else {
    raise InvalidField("invalid committed shared-message address")
  }
  self.scan_sohm_raw_object_header(address, state, depth + 1)
}

///|
fn Hdf5File::scan_sohm_raw_object_header(
  self : Hdf5File,
  address : UInt64,
  state : SharedMessageScanState,
  depth : Int32,
) -> Unit raise Hdf5Error {
  guard depth < 128 else {
    raise InvalidField("committed shared-message nesting is too deep")
  }
  if state.visited.contains(address) {
    return
  }
  let header = parse_object_header(
    self.bytes,
    address,
    self.superblock.offset_size,
    self.superblock.length_size,
    self.superblock.base_address,
  )
  state.visited.push(address)
  state.headers.push(address)
  self.scan_sohm_object_messages(header, state, depth)
}

///|
fn Hdf5File::scan_sohm_object_messages(
  self : Hdf5File,
  header : ObjectHeader,
  state : SharedMessageScanState,
  depth : Int32,
) -> Unit raise Hdf5Error {
  for message in header.messages {
    let message_flags = message.flags.to_int()
    if message.msg_type == msg_attribute {
      if (message_flags & shared_message_flag) != 0 {
        self.scan_sohm_shared_wrapper(
          message.data,
          msg_attribute,
          state,
          depth + 1,
        )
      } else {
        self.scan_sohm_attribute_payload(message.data, state, depth + 1)
      }
    } else if message.msg_type == msg_attribute_info {
      guard (message_flags & shared_message_flag) == 0 else {
        raise UnsupportedFeature(
          "shared attribute info messages are unsupported",
        )
      }
      self.scan_sohm_dense_attributes(message, state, depth + 1)
    } else if (message_flags & shared_message_flag) != 0 {
      self.scan_sohm_shared_wrapper(
        message.data,
        message.msg_type,
        state,
        depth + 1,
      )
    }
  }
}

///|
fn Hdf5File::scan_sohm_preserved_object_header(
  self : Hdf5File,
  address : UInt64,
  state : SharedMessageScanState,
  depth : Int32,
) -> Unit raise Hdf5Error {
  if state.visited.contains(address) {
    return
  }
  guard depth < 128 else {
    raise InvalidField("retained SOHM target nesting is too deep")
  }
  let header = parse_object_header(
    self.bytes,
    address,
    self.superblock.offset_size,
    self.superblock.length_size,
    self.superblock.base_address,
  )
  state.visited.push(address)
  state.headers.push(address)
  self.scan_sohm_object_messages(header, state, depth)
}

///|
fn Hdf5File::sohm_attribute_payload_heap_refs(
  self : Hdf5File,
  payload : Bytes,
  refs : Array[UInt64],
) -> Unit raise Hdf5Error {
  let fields = parse_attribute_fields(
    payload,
    b'\x00',
    self.superblock.length_size,
    shared_messages=Some(self.shared_messages),
  )
  if !(datatype_contains_vlen(fields.datatype) ||
    datatype_contains_reference(fields.datatype)) {
    return
  }
  let count = fields.dataspace.element_count()
  guard count >= 0L && count <= 0x7FFFFFFFL else {
    raise InvalidField("shared attribute element count is too large")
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

///|
fn Hdf5File::object_metadata_global_heap_refs(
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
      raise InvalidField("shared attribute element count is too large")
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
fn Hdf5File::sohm_collect_heap_payload_refs(
  self : Hdf5File,
  entry : SharedMessageTableEntry,
  storage : SharedMessageIndexStorage,
  refs : Array[UInt64],
) -> Unit raise Hdf5Error {
  let attr_flag = 1 << msg_attribute
  if (entry.message_types & attr_flag) == 0 {
    return
  }
  match storage.heap {
    Some(heap) =>
      for heap_id in storage.heap_ids {
        let payload = heap.get_data(heap_id)
        if entry.message_types == attr_flag {
          self.sohm_attribute_payload_heap_refs(payload, refs)
        } else {
          self.sohm_attribute_payload_heap_refs(payload, refs) catch {
            _ => ()
          }
        }
      }
    None => ()
  }
}

///|
fn Hdf5File::sohm_collect_in_oh_target_refs(
  self : Hdf5File,
  storage : SharedMessageIndexStorage,
  refs : Array[UInt64],
) -> Unit raise Hdf5Error {
  for target in storage.in_oh_targets {
    let header = self.object_header_at(target.address)
    self.object_metadata_global_heap_refs(header, refs)
  }
}

///|
fn Hdf5File::sohm_collect_index_heap_refs(
  self : Hdf5File,
  entry : SharedMessageTableEntry,
  storage : SharedMessageIndexStorage,
  refs : Array[UInt64],
) -> Unit raise Hdf5Error {
  self.sohm_collect_heap_payload_refs(entry, storage, refs)
  self.sohm_collect_in_oh_target_refs(storage, refs)
}

///|
fn Hdf5File::append_global_heap_sections(
  self : Hdf5File,
  refs : Array[UInt64],
  sections : Array[Hdf5FreeSection],
) -> Unit raise Hdf5Error {
  for address in refs {
    let section = self.global_heap_collection_section(address)
    metadata_add_region(sections, section.address, section.size)
  }
}

///|
fn Hdf5File::collect_sohm_live_scan(
  self : Hdf5File,
  table : SharedMessageTableState,
  storages : Array[SharedMessageIndexStorage],
) -> SharedMessageScanState raise Hdf5Error {
  let heaps : Array[FractalHeap?] = []
  for storage in storages {
    heaps.push(storage.heap)
  }
  let state : SharedMessageScanState = {
    table,
    storages,
    refs: Array::make(table.entries.length(), false),
    heaps,
    visited: [],
    headers: [],
  }
  for address in self.reachable_object_addresses() {
    self.scan_sohm_raw_object_header(address, state, 0)
  }
  let expanded = Array::make(table.entries.length(), false)
  let mut remaining = true
  while remaining {
    remaining = false
    for index in 0..<table.entries.length() {
      let entry = table.entries[index]
      if entry.message_count == 0 {
        continue
      }
      if !state.refs[index] {
        for target in storages[index].in_oh_targets {
          if state.headers.contains(target.address) {
            state.refs[index] = true
            remaining = true
            break
          }
        }
      }
      if state.refs[index] && !expanded[index] {
        expanded[index] = true
        remaining = true
        let storage = storages[index]
        let attr_flag = 1 << msg_attribute
        if (entry.message_types & attr_flag) != 0 {
          match storage.heap {
            Some(heap) =>
              for heap_id in storage.heap_ids {
                let payload = heap.get_data(heap_id)
                if entry.message_types == attr_flag {
                  self.scan_sohm_attribute_payload(payload, state, 1)
                } else {
                  self.scan_sohm_attribute_payload(payload, state, 1) catch {
                    _ => ()
                  }
                }
              }
            None => ()
          }
        }
        for target in storage.in_oh_targets {
          self.scan_sohm_preserved_object_header(target.address, state, 1)
        }
      }
    }
  }
  state
}

///|
fn sections_overlap_single(
  sections : Array[Hdf5FreeSection],
  section : Hdf5FreeSection,
) -> Bool {
  fn overlaps(
    left_address : UInt64,
    left_size : UInt64,
    right_address : UInt64,
    right_size : UInt64,
  ) -> Bool {
    if left_size == 0UL || right_size == 0UL {
      return false
    }
    if left_address > 0xFFFFFFFFFFFFFFFFUL - left_size ||
      right_address > 0xFFFFFFFFFFFFFFFFUL - right_size {
      return true
    }
    left_address < right_address + right_size &&
    right_address < left_address + left_size
  }
  sections.any(existing => {
    overlaps(section.address, section.size, existing.address, existing.size)
  })
}

///|
fn section_covered_by_sections(
  sections : Array[Hdf5FreeSection],
  target : Hdf5FreeSection,
) -> Bool {
  sections.any(section => {
    section.address <= target.address &&
    target.address + target.size <= section.address + section.size
  })
}

///|
fn subtract_protected_sections(
  regions : Array[Hdf5FreeSection],
  keep_sections : Array[Hdf5FreeSection],
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let result : Array[Hdf5FreeSection] = []
  for region in regions {
    let mut pieces : Array[Hdf5FreeSection] = [region]
    for keep in keep_sections {
      let next : Array[Hdf5FreeSection] = []
      let keep_end = keep.address + keep.size
      for piece in pieces {
        let piece_end = piece.address + piece.size
        if piece.address < keep_end && keep.address < piece_end {
          if piece.address < keep.address {
            next.push({
              address: piece.address,
              size: keep.address - piece.address,
              section_type: piece.section_type,
            })
          }
          if keep_end < piece_end {
            next.push({
              address: keep_end,
              size: piece_end - keep_end,
              section_type: piece.section_type,
            })
          }
        } else {
          next.push(piece)
        }
      }
      pieces = next
    }
    metadata_add_regions(result, pieces)
  }
  result
}

///|
fn add_candidate_section(
  candidates : Array[Hdf5FreeSection],
  occupied : Array[Hdf5FreeSection],
  existing_release : Array[Hdf5FreeSection],
  section : Hdf5FreeSection,
) -> Unit raise Hdf5Error {
  guard section.size > 0UL else { return }
  guard !sections_overlap_single(occupied, section) else {
    raise InvalidField("SOHM candidate overlaps live metadata or storage")
  }
  if sections_overlap_single(existing_release, section) {
    guard section_covered_by_sections(existing_release, section) else {
      raise InvalidField("SOHM candidate partially overlaps released storage")
    }
    return
  }
  if sections_overlap_single(candidates, section) {
    guard section_covered_by_sections(candidates, section) else {
      raise InvalidField("SOHM candidates overlap each other")
    }
    return
  }
  metadata_add_region(candidates, section.address, section.size)
}

///|
fn Hdf5File::free_space_manager_storage_sections(
  self : Hdf5File,
) -> Array[Hdf5FreeSection] raise Hdf5Error {
  let info = match self.file_space_info() {
    Some(info) => info
    None => return []
  }
  let superblock = self.superblock
  let undefined = heap_undefined_address(superblock.offset_size)
  let result : Array[Hdf5FreeSection] = []
  for address in info.manager_addresses {
    if address == undefined {
      continue
    }
    let header = parse_source_free_space_manager_header(
      self.metadata_source(),
      address,
      superblock.offset_size,
      superblock.length_size,
      superblock.base_address,
      1,
    )
    metadata_add_region(
      result,
      header.address,
      free_space_manager_header_size(
        superblock.offset_size,
        superblock.length_size,
      ).to_uint64(),
    )
    if header.serialized_sections > 0UL {
      verify_free_space_section_image(
        self.metadata_source(),
        header,
        superblock.offset_size,
        superblock.base_address,
        superblock.superblock_end.to_uint64(),
        superblock.end_of_file_address,
      )
      |> ignore
      metadata_add_region(result, header.section_address, header.allocated_size)
    }
  }
  result
}

///|
fn encode_shared_message_table(
  entries : Array[SharedMessageTableEntry],
  offset_size : Int32,
) -> Bytes {
  let buffer = @buffer.Buffer::Buffer()
  buffer.write_bytes(b"SMTB")
  for entry in entries {
    buffer.write_byte(b'\x00')
    buffer.write_byte(entry.index_type.to_byte())
    buffer.write_uint16_le(entry.message_types.to_uint16())
    buffer.write_uint_le(entry.minimum_size)
    buffer.write_uint16_le(entry.list_max.to_uint16())
    buffer.write_uint16_le(entry.btree_min.to_uint16())
    buffer.write_uint16_le(entry.message_count.to_uint16())
    write_uint_width(buffer, entry.index_address, offset_size)
    write_uint_width(buffer, entry.heap_address, offset_size)
  }
  buffer.write_uint_le(metadata_checksum(buffer.to_bytes(), 0, buffer.length()))
  buffer.to_bytes()
}

///|
fn Hdf5File::plan_shared_message_reclamation(
  self : Hdf5File,
  existing_release : Array[Hdf5FreeSection],
) -> SharedMessageReclamation? raise Hdf5Error {
  guard self.source is None else { return None }
  let info = match self.file_space_info() {
    Some(info) if supports_persisted_raw_space(info) => info
    _ => return None
  }
  let table = match self.parse_shared_message_table_state() {
    Some(table) => table
    None => return None
  }
  validate_shared_message_table_state(table, self.superblock.offset_size)
  if table.entries.all(entry => entry.message_count == 0) {
    return None
  }
  let storages : Array[SharedMessageIndexStorage] = []
  for entry in table.entries {
    if entry.message_count == 0 {
      storages.push({
        sections: [],
        heap: None,
        heap_ids: [],
        in_oh_targets: [],
      })
    } else {
      storages.push(self.sohm_index_storage(entry))
    }
  }
  let scan = self.collect_sohm_live_scan(table, storages)
  let candidates : Array[Int32] = []
  for index in 0..<table.entries.length() {
    if table.entries[index].message_count == 0 || scan.refs[index] {
      continue
    }
    candidates.push(index)
  }
  let occupied : Array[Hdf5FreeSection] = []
  metadata_add_region(occupied, table.address, table.size.to_uint64())
  let extension_address = self.superblock.superblock_extension_address
  if self.superblock.version >= 2 &&
    extension_address != heap_undefined_address(self.superblock.offset_size) {
    let extension = parse_object_header(
      self.bytes,
      extension_address,
      self.superblock.offset_size,
      self.superblock.length_size,
      self.superblock.base_address,
    )
    metadata_add_regions(
      occupied,
      self.object_header_storage_sections(extension_address, extension),
    )
  }
  metadata_add_regions(occupied, self.free_space_manager_storage_sections())
  let reachable = self.reachable_object_addresses()
  let keep_sections : Array[Hdf5FreeSection] = []
  let live_heap_refs : Array[UInt64] = []
  for address in scan.headers {
    let header = self.object_header_at(address)
    let metadata_sections = self.object_metadata_storage_sections(
      address, header,
    )
    metadata_add_regions(occupied, metadata_sections)
    if !reachable.contains(address) {
      metadata_add_regions(keep_sections, metadata_sections)
    }
    let heap_refs : Array[UInt64] = []
    self.object_global_heap_refs(header, heap_refs)
    for heap_address in heap_refs {
      if !live_heap_refs.contains(heap_address) {
        live_heap_refs.push(heap_address)
      }
    }
    self.append_global_heap_sections(heap_refs, occupied)
    if !reachable.contains(address) {
      let metadata_heap_refs : Array[UInt64] = []
      self.object_metadata_global_heap_refs(header, metadata_heap_refs)
      for heap_address in metadata_heap_refs {
        if !live_heap_refs.contains(heap_address) {
          live_heap_refs.push(heap_address)
        }
      }
      self.append_global_heap_sections(metadata_heap_refs, keep_sections)
    }
    if object_kind(header) == Dataset {
      let metadata = read_dataset_metadata(
        header,
        self.superblock.offset_size,
        self.superblock.length_size,
      )
      metadata_add_regions(
        occupied,
        self.deletion_raw_sections(header, metadata),
      )
    }
  }
  for index in 0..<table.entries.length() {
    if table.entries[index].message_count > 0 && !candidates.contains(index) {
      metadata_add_regions(occupied, storages[index].sections)
      let heap_refs : Array[UInt64] = []
      self.sohm_collect_index_heap_refs(
        table.entries[index],
        storages[index],
        heap_refs,
      )
      for heap_address in heap_refs {
        if !live_heap_refs.contains(heap_address) {
          live_heap_refs.push(heap_address)
        }
      }
      self.append_global_heap_sections(heap_refs, occupied)
      self.append_global_heap_sections(heap_refs, keep_sections)
    }
  }
  let candidate_sections : Array[Hdf5FreeSection] = []
  let undefined = heap_undefined_address(self.superblock.offset_size)
  let file_size = self.bytes.length().to_uint64()
  let candidate_heap_refs : Array[UInt64] = []
  for index in candidates {
    self.sohm_collect_heap_payload_refs(
      table.entries[index],
      storages[index],
      candidate_heap_refs,
    )
    self.sohm_collect_in_oh_target_refs(storages[index], candidate_heap_refs)
  }
  for heap_address in candidate_heap_refs {
    if live_heap_refs.contains(heap_address) {
      continue
    }
    let section = self.global_heap_collection_section(heap_address)
    let absolute = source_address_to_offset(
      section.address,
      self.superblock.base_address,
    )
    guard absolute >= self.superblock.superblock_end.to_uint64() &&
      absolute <= file_size &&
      section.size <= file_size - absolute else {
      raise InvalidField("SOHM global heap lies outside the metadata region")
    }
    add_candidate_section(
      candidate_sections, occupied, existing_release, section,
    )
  }
  for index in candidates {
    for section in storages[index].sections {
      let absolute = source_address_to_offset(
        section.address,
        self.superblock.base_address,
      )
      guard absolute >= self.superblock.superblock_end.to_uint64() &&
        absolute <= file_size &&
        section.size <= file_size - absolute else {
        raise InvalidField("SOHM storage lies outside the metadata region")
      }
      add_candidate_section(
        candidate_sections, occupied, existing_release, section,
      )
    }
    for target in storages[index].in_oh_targets {
      let header = self.object_header_at(target.address)
      let metadata_sections = self.object_metadata_storage_sections(
        target.address,
        header,
      )
      for section in metadata_sections {
        if sections_overlap_single(occupied, section) {
          guard section_covered_by_sections(occupied, section) else {
            raise InvalidField(
              "SOHM target metadata partially overlaps live storage",
            )
          }
          continue
        }
        let absolute = source_address_to_offset(
          section.address,
          self.superblock.base_address,
        )
        guard absolute >= self.superblock.superblock_end.to_uint64() &&
          absolute <= file_size &&
          section.size <= file_size - absolute else {
          raise InvalidField(
            "SOHM target metadata lies outside the metadata region",
          )
        }
        add_candidate_section(
          candidate_sections, occupied, existing_release, section,
        )
      }
    }
  }
  let raw = self.raw_space_state(info)
  self.validate_metadata_release(candidate_sections, raw)
  let patched_entries : Array[SharedMessageTableEntry] = []
  for index in 0..<table.entries.length() {
    let entry = table.entries[index]
    if candidates.contains(index) {
      patched_entries.push({
        ..entry,
        index_type: if entry.index_type == 1 && entry.btree_min > 0 {
          0
        } else {
          entry.index_type
        },
        message_count: 0,
        index_address: undefined,
        heap_address: undefined,
      })
    } else {
      patched_entries.push(entry)
    }
  }
  let table_bytes = encode_shared_message_table(
    patched_entries,
    self.superblock.offset_size,
  )
  guard table_bytes.length() == table.size else {
    raise InvalidField("repatched shared-message table changed size")
  }
  let regions : Array[Hdf5FreeSection] = []
  metadata_add_regions(
    regions,
    subtract_protected_sections(existing_release, keep_sections),
  )
  metadata_add_regions(regions, candidate_sections)
  Some({ table_address: table.address, table_bytes, regions, })
}

///|
/// Commits unreachable-object metadata, additionally reclaiming SOHM indexes
/// and heaps that no reachable shared message still references. SOHM planning
/// and commit errors are propagated so retained location-one targets are never
/// released as ordinary unreachable object metadata.
fn Hdf5File::commit_shared_message_reclamation_bytes(
  self : Hdf5File,
  existing_release : Array[Hdf5FreeSection],
) -> Bytes raise Hdf5Error {
  let planned = self.plan_shared_message_reclamation(existing_release)
  match planned {
    None => self.commit_metadata_release_bytes(existing_release)
    Some(plan) => {
      let output = self.bytes.to_fixedarray()
      let table_offset = address_to_offset(
        plan.table_address,
        self.superblock.base_address,
      )
      patch_heap_output_bytes(output, table_offset, plan.table_bytes)
      let tail = @buffer.Buffer::Buffer()
      self.commit_metadata_release(output, tail, plan.regions)
      self.finish_appended_image(output, tail)
    }
  }
}
