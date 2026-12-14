///|
/// One attribute message that can be carried into rebuilt compact or dense
/// storage. `data` is the attribute-message payload without its object-header
/// message prefix.
priv struct EditableAttribute {
  name : String
  creation_order : UInt64
  flags : Byte
  data : Bytes
}

///|
fn editable_uint_fits_width(value : UInt64, width : Int32) -> Bool {
  width >= 8 || value < 1UL << (width * 8)
}

///|
/// Layout of an object header whose initial chunk will be replaced by a
/// continuation message. The chunk size itself is never changed.
priv struct ObjectHeaderRewritePlan {
  version : Int32
  offset : Int32
  flags : Int32
  body_start : Int32
  body_size : Int32
  checksum_offset : Int32
  track_order : Bool
}

///|
fn editable_attribute_name(data : Bytes) -> String raise Hdf5Error {
  let reader = Reader::new(data)
  let version = reader.read_u8().to_int()
  guard version >= 1 && version <= 3 else {
    raise UnsupportedFeature("unsupported attribute message version")
  }
  if version == 1 {
    let _reserved = reader.read_u8()
  } else {
    let _flags = reader.read_u8()
  }
  let name_size = reader.read_u16_le().to_int()
  let _datatype_size = reader.read_u16_le().to_int()
  let _dataspace_size = reader.read_u16_le().to_int()
  if version >= 3 {
    let _encoding = reader.read_u8()
  }
  guard name_size > 0 else {
    raise InvalidField("attribute message has no name")
  }
  let name_bytes = reader.read_bytes(name_size)
  decode_c_string(name_bytes)
}

///|
/// Collects every attribute message on an object in creation/read order.
/// Shared messages are resolved so rebuilt storage can contain local payloads.
fn Hdf5File::editable_attributes(
  self : Hdf5File,
  header : ObjectHeader,
) -> Array[EditableAttribute] raise Hdf5Error {
  let attributes : Array[EditableAttribute] = []
  let dense : Array[EditableAttribute] = []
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
    let heap_address = reader.read_uint_le(self.superblock.offset_size)
    let name_index_address = reader.read_uint_le(self.superblock.offset_size)
    let undefined = heap_undefined_address(self.superblock.offset_size)
    let order_index_address = if (flags & 2) != 0 {
      reader.read_uint_le(self.superblock.offset_size)
    } else {
      undefined
    }
    if heap_address != undefined {
      let ordered = (flags & 2) != 0 && order_index_address != undefined
      let index_address = if ordered {
        order_index_address
      } else if name_index_address != undefined {
        name_index_address
      } else {
        raise InvalidField("dense attributes have no name or order index")
      }
      let heap = parse_fractal_heap(
        self.bytes,
        heap_address,
        self.superblock.offset_size,
        self.superblock.length_size,
        self.superblock.base_address,
        custom_filters=self.custom_filters,
      )
      let records = read_metadata_btree_records(
        self.bytes,
        index_address,
        self.superblock.offset_size,
        self.superblock.length_size,
        self.superblock.base_address,
        [8, 9],
      )
      for record in records {
        let record_flags = record.flags.to_int()
        let data = if (record_flags & shared_message_flag) != 0 {
          self.shared_messages.resolve_sohm_heap_id(
            record.heap_id,
            msg_attribute,
          )
        } else {
          heap.get_data(record.heap_id)
        }
        dense.push({
          name: editable_attribute_name(data),
          creation_order: record.creation_order,
          flags: (record_flags & (0xFF ^ shared_message_flag)).to_byte(),
          data,
        })
      }
      if !ordered {
        dense.sort_by((left, right) => {
          if left.name < right.name {
            -1
          } else if left.name > right.name {
            1
          } else {
            0
          }
        })
        for index in 0..<dense.length() {
          dense[index] = {
            name: dense[index].name,
            creation_order: index.to_uint64(),
            flags: dense[index].flags,
            data: dense[index].data,
          }
        }
      }
      attributes.append(dense)
    } else {
      guard name_index_address == undefined && order_index_address == undefined else {
        raise InvalidField("attribute index is present without a fractal heap")
      }
    }
  }
  let mut next_order = 0UL
  for attribute in attributes {
    if attribute.creation_order >= next_order {
      next_order = attribute.creation_order + 1UL
    }
  }
  for message in header.messages {
    if message.msg_type == msg_attribute {
      let message_flags = message.flags.to_int()
      let data = if (message_flags & shared_message_flag) != 0 {
        self.shared_messages.resolve_shared_message(
          message.data,
          msg_attribute,
          [],
        )
      } else {
        message.data
      }
      attributes.push({
        name: editable_attribute_name(data),
        creation_order: next_order,
        flags: (message_flags & (0xFF ^ shared_message_flag)).to_byte(),
        data,
      })
      next_order = next_order + 1UL
    }
  }
  attributes
}

///|
fn Hdf5File::editable_dense_attribute_filters(
  self : Hdf5File,
  header : ObjectHeader,
) -> MetadataHeapFilters raise Hdf5Error {
  let offset_size = self.superblock.offset_size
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
    if heap_address == undefined {
      continue
    }
    let heap = parse_fractal_heap(
      self.bytes,
      heap_address,
      offset_size,
      self.superblock.length_size,
      self.superblock.base_address,
      custom_filters=self.custom_filters,
    )
    if heap.encoded_filters.length() > 0 {
      return MetadataHeapFilters::from_heap(heap)
    }
  }
  MetadataHeapFilters::empty()
}

///|
fn editable_attribute_index(
  attributes : Array[EditableAttribute],
  name : String,
) -> Int32? {
  attributes.search_by(attribute => attribute.name == name)
}

///|
fn validate_editable_attribute_name(name : String) -> Unit raise Hdf5Error {
  let encoded = @utf8.encode(name)
  guard encoded.length() > 0 && encoded.length() < 65535 else {
    raise InvalidArgument("attribute name is empty or too long")
  }
  for byte in encoded {
    guard byte != b'\x00' else {
      raise InvalidArgument("attribute names cannot contain NUL")
    }
  }
}

///|
fn rewrite_attribute_name(
  data : Bytes,
  new_name : String,
) -> Bytes raise Hdf5Error {
  let reader = Reader::new(data)
  let version = reader.read_u8().to_int()
  guard version >= 1 && version <= 3 else {
    raise UnsupportedFeature("unsupported attribute message version")
  }
  let flags = if version == 1 {
    let _reserved = reader.read_u8()
    b'\x00'
  } else {
    reader.read_u8()
  }
  let name_size = reader.read_u16_le().to_int()
  let datatype_size = reader.read_u16_le().to_int()
  let dataspace_size = reader.read_u16_le().to_int()
  if version >= 3 {
    let _encoding = reader.read_u8()
  }
  let _old_name = reader.read_bytes(name_size)
  if version == 1 {
    reader.skip(round_up_to_eight(name_size) - name_size)
  }
  let datatype = reader.read_bytes(datatype_size)
  if version == 1 {
    reader.skip(round_up_to_eight(datatype_size) - datatype_size)
  }
  let dataspace = reader.read_bytes(dataspace_size)
  let value = reader.read_bytes(reader.remaining())
  let encoded_name = @utf8.encode(new_name)
  guard encoded_name.length() + 1 <= 65535 &&
    datatype.length() <= 65535 &&
    dataspace.length() <= 65535 else {
    raise InvalidArgument("renamed attribute message is too large")
  }
  let buffer = @buffer.Buffer::Buffer(
    size_hint=9 +
      encoded_name.length() +
      1 +
      datatype.length() +
      dataspace.length() +
      value.length(),
  )
  buffer.write_byte(b'\x03')
  buffer.write_byte(flags)
  buffer.write_uint16_le((encoded_name.length() + 1).to_uint16())
  buffer.write_uint16_le(datatype.length().to_uint16())
  buffer.write_uint16_le(dataspace.length().to_uint16())
  buffer.write_byte(b'\x01')
  writer_write_bytes(buffer, encoded_name)
  buffer.write_byte(b'\x00')
  writer_write_bytes(buffer, datatype)
  writer_write_bytes(buffer, dataspace)
  writer_write_bytes(buffer, value)
  buffer.to_bytes()
}

///|
fn attribute_values_contain_reference(values : Hdf5WriteValues) -> Bool {
  match values {
    ObjectReferenceValues(_) => true
    StructuredValues(datatype, _) => datatype_contains_reference(datatype)
    _ => false
  }
}

///|
fn Hdf5File::editable_reference_objects(
  self : Hdf5File,
) -> Array[WritableObject] raise Hdf5Error {
  let objects : Array[WritableObject] = [
    {
      path: "/",
      kind: WritableGroup,
      address: self.superblock.root_group_object_header,
      raw_address: self.superblock.root_group_object_header,
      dataspace: None,
    },
  ]
  for node in self.walk() {
    if node.address == 0UL || node.kind == Unknown {
      continue
    }
    let kind = match node.kind {
      Group => WritableGroup
      Dataset => WritableDatasetObject(0)
      Datatype => WritableCommittedDatatype(0)
      Unknown => continue
    }
    let dataspace = if node.kind == Dataset {
      Some(self.read_dataset_metadata(node.path).dataspace)
    } else {
      None
    }
    objects.push({
      path: node.path,
      kind,
      address: node.address,
      raw_address: node.address,
      dataspace,
    })
  }
  objects
}

///|
fn Hdf5File::validate_editable_attribute_reference_target(
  self : Hdf5File,
  path : String,
  name : String,
  targets : Array[WritableAttribute],
) -> Unit raise Hdf5Error {
  let canonical = canonical_writer_path(path)
  let attributes = self.attributes(canonical)
  guard attributes.search_by(attribute => attribute.name == name) is Some(_) else {
    raise InvalidArgument(
      "attribute reference attribute does not exist: " + canonical + "." + name,
    )
  }
  if targets.search_by(target => {
      target.object_path == canonical && target.name == name
    })
    is None {
    targets.push({
      object_path: canonical,
      name,
      dimensions: [],
      dataspace_kind: Scalar,
      values: Int8Values([]),
      creation_order: 0UL,
    })
  }
}

///|
fn Hdf5File::collect_editable_attribute_references(
  self : Hdf5File,
  datatype : Datatype,
  value : DatasetValue,
  targets : Array[WritableAttribute],
) -> Unit raise Hdf5Error {
  match datatype.class {
    6 =>
      match value {
        Compound(fields) =>
          for index in 0..<fields.length() {
            self.collect_editable_attribute_references(
              datatype.compound_members[index].datatype,
              fields[index].value,
              targets,
            )
          }
        _ => ()
      }
    7 =>
      if datatype.reference_kind == 4 {
        match value {
          AttributeReference(Some(path), name) =>
            self.validate_editable_attribute_reference_target(
              path, name, targets,
            )
          _ => ()
        }
      }
    9 =>
      match value {
        Sequence(items) =>
          for item in items {
            self.collect_editable_attribute_references(
              datatype.base_types[0],
              item,
              targets,
            )
          }
        _ => ()
      }
    10 =>
      match value {
        Elements(items) =>
          for item in items {
            self.collect_editable_attribute_references(
              datatype.base_types[0],
              item,
              targets,
            )
          }
        _ => ()
      }
    _ => ()
  }
}

///|
fn encode_new_attribute_message(
  name : String,
  dimensions : Array[UInt64],
  dataspace_kind : DataspaceKind,
  values : Hdf5WriteValues,
  heap : WritableGlobalHeap,
  objects : Array[WritableObject],
  reference_address_size : Int32,
) -> Bytes raise Hdf5Error {
  match dataspace_kind {
    Null => {
      guard dimensions.length() == 0 && writer_value_count(values) == 0 else {
        raise InvalidArgument("null attribute values must be empty")
      }
      match values {
        StructuredValues(datatype, _) => validate_writer_datatype(datatype, 0)
        _ => raise InvalidArgument("null attribute values require a datatype")
      }
    }
    _ =>
      validate_write_values(
        dimensions,
        values,
        reference_address_size=Some(reference_address_size),
      )
  }
  let encoded = encode_write_values(
    values,
    heap~,
    objects~,
    reference_address_size~,
  )
  let encoded_name = @utf8.encode(name)
  let dataspace = match dataspace_kind {
    Null => encode_null_dataspace()
    _ => encode_dataspace(dimensions)
  }
  guard encoded_name.length() + 1 <= 65535 &&
    encoded.datatype.length() <= 65535 &&
    dataspace.length() <= 65535 else {
    raise InvalidArgument("attribute message is too large")
  }
  let buffer = @buffer.Buffer::Buffer(
    size_hint=9 +
      encoded_name.length() +
      1 +
      encoded.datatype.length() +
      dataspace.length() +
      encoded.payload.length(),
  )
  buffer.write_byte(b'\x03')
  buffer.write_byte(b'\x00')
  buffer.write_uint16_le((encoded_name.length() + 1).to_uint16())
  buffer.write_uint16_le(encoded.datatype.length().to_uint16())
  buffer.write_uint16_le(dataspace.length().to_uint16())
  buffer.write_byte(b'\x01')
  writer_write_bytes(buffer, encoded_name)
  buffer.write_byte(b'\x00')
  writer_write_bytes(buffer, encoded.datatype)
  writer_write_bytes(buffer, dataspace)
  writer_write_bytes(buffer, encoded.payload)
  buffer.to_bytes()
}

///|
fn editable_values_heap(
  values : Hdf5WriteValues,
  objects : Array[WritableObject],
  reference_address_size : Int32,
  regions : Array[Bytes],
  region_address : UInt64,
  external_references : Array[WritableExternalReference],
) -> WritableGlobalHeap raise Hdf5Error {
  let strings : Array[String] = []
  collect_heap_strings(strings, values)
  let empty = {
    address: 0UL,
    region_address,
    strings,
    regions,
    sequences: [],
    external_references,
  }
  let sequences : Array[Bytes] = []
  match values {
    StructuredValues(datatype, items) =>
      for item in items {
        collect_heap_structured_strings(strings, datatype, item)
        collect_heap_sequences(
          sequences,
          datatype,
          item,
          heap=empty,
          objects~,
          reference_address_size~,
          vlen_address_size=reference_address_size,
        )
      }
    _ => ()
  }
  {
    address: 0UL,
    region_address,
    strings,
    regions,
    sequences,
    external_references,
  }
}

///|
fn encode_editable_compact_attribute_info(
  offset_size : Int32,
  track_order : Bool,
  max_creation_order : UInt64,
) -> Bytes {
  let buffer = @buffer.Buffer::Buffer(size_hint=20)
  buffer.write_byte(b'\x00')
  buffer.write_byte(if track_order { b'\x01' } else { b'\x00' })
  if track_order {
    buffer.write_uint16_le(max_creation_order.to_uint16())
  }
  write_uint_width(buffer, heap_undefined_address(offset_size), offset_size)
  write_uint_width(buffer, heap_undefined_address(offset_size), offset_size)
  buffer.to_bytes()
}

///|
fn encode_dense_attribute_info(
  offset_size : Int32,
  max_creation_order : UInt64,
  heap_address : UInt64,
  name_index_address : UInt64,
  order_index_address : UInt64,
) -> Bytes {
  let buffer = @buffer.Buffer::Buffer(size_hint=2 + 2 + 3 * offset_size)
  buffer.write_byte(b'\x00')
  buffer.write_byte(b'\x03')
  buffer.write_uint16_le(max_creation_order.to_uint16())
  write_uint_width(buffer, heap_address, offset_size)
  write_uint_width(buffer, name_index_address, offset_size)
  write_uint_width(buffer, order_index_address, offset_size)
  buffer.to_bytes()
}

///|
fn encode_editable_dense_storage(
  entries : Array[WritableDenseHeapEntry],
  heap_address : UInt64,
  offset_size : Int32,
  length_size : Int32,
  metadata_filters~ : Array[Filter] = [],
  encoded_filters~ : Bytes = b"",
  name_index_address~ : UInt64? = None,
  order_index_address~ : UInt64? = None,
) -> (Bytes, Bytes, Bytes) raise Hdf5Error {
  guard writer_dense_entries_fit(entries, kind=WritableDenseAttributes) else {
    raise InvalidField("dense attribute metadata is not available")
  }
  writer_sort_dense_entries(entries)
  let record_size = 17
  let max_heap_bits = 40
  let id_length = 8
  let minimum_block_size = 1024
  let (heap_bytes, ids) = encode_writer_dense_heap_storage(
    entries,
    heap_address,
    id_length,
    minimum_block_size,
    max_heap_bits,
    offset_size~,
    length_size~,
    metadata_filters~,
    encoded_filters~,
  )
  let index_address = match name_index_address {
    Some(address) => address
    None => heap_address + heap_bytes.length().to_uint64()
  }
  let records : Array[Bytes] = []
  for index in 0..<entries.length() {
    let record = @buffer.Buffer::Buffer(size_hint=record_size)
    writer_write_bytes(record, ids[index])
    record.write_byte(entries[index].flags)
    record.write_uint_le(entries[index].creation_order.to_uint())
    record.write_uint_le(entries[index].hash)
    guard record.length() == record_size else {
      raise InvalidField("dense attribute B-tree record size mismatch")
    }
    records.push(record.to_bytes())
  }
  let order_indices : Array[Int32] = []
  for index in 0..<entries.length() {
    order_indices.push(index)
  }
  order_indices.sort_by((left, right) => {
    let left_order = entries[left].creation_order
    let right_order = entries[right].creation_order
    if left_order < right_order {
      -1
    } else if left_order > right_order {
      1
    } else if entries[left].name < entries[right].name {
      -1
    } else if entries[left].name > entries[right].name {
      1
    } else {
      0
    }
  })
  let order_records : Array[Bytes] = []
  for index in order_indices {
    let order_record = @buffer.Buffer::Buffer(size_hint=13)
    writer_write_bytes(order_record, ids[index])
    order_record.write_byte(entries[index].flags)
    order_record.write_uint_le(entries[index].creation_order.to_uint())
    guard order_record.length() == 13 else {
      raise InvalidField("dense attribute order B-tree record size mismatch")
    }
    order_records.push(order_record.to_bytes())
  }
  let index_bytes = encode_writer_metadata_btree(
    8,
    writer_dense_btree_node_size,
    record_size,
    records,
    index_address,
    offset_size~,
    length_size~,
  )
  let order_index_address = match order_index_address {
    Some(address) => address
    None => index_address + index_bytes.length().to_uint64()
  }
  let order_bytes = encode_writer_metadata_btree(
    9,
    writer_dense_btree_node_size,
    13,
    order_records,
    order_index_address,
    offset_size~,
    length_size~,
  )
  (heap_bytes, index_bytes, order_bytes)
}

///|
fn encode_edit_message(
  version : Int32,
  order_size : Int32,
  msg_type : Int32,
  flags : Byte,
  data : Bytes,
  creation_order : UInt64,
) -> Bytes raise Hdf5Error {
  let padding = if version == 1 {
    round_up_to_eight(data.length()) - data.length()
  } else {
    0
  }
  let encoded_size = data.length() + padding
  guard encoded_size <= 65535 else {
    raise InvalidField("object header message is too large")
  }
  let buffer = @buffer.Buffer::Buffer(
    size_hint=(if version == 1 { 8 } else { 4 + order_size }) + encoded_size,
  )
  if version == 1 {
    buffer.write_uint16_le(msg_type.to_uint16())
    buffer.write_uint16_le(encoded_size.to_uint16())
    buffer.write_byte(flags)
    writer_write_zeros(buffer, 3)
  } else {
    buffer.write_byte(msg_type.to_byte())
    buffer.write_uint16_le(encoded_size.to_uint16())
    buffer.write_byte(flags)
    if order_size == 2 {
      guard creation_order <= 65535UL else {
        raise InvalidField("attribute creation order exceeds its header field")
      }
      buffer.write_uint16_le(creation_order.to_uint16())
    }
  }
  writer_write_bytes(buffer, data)
  if padding > 0 {
    writer_write_zeros(buffer, padding)
  }
  buffer.to_bytes()
}

///|
fn object_header_rewrite_plan(
  bytes : Bytes,
  offset : Int32,
  offset_size : Int32,
  length_size : Int32,
) -> ObjectHeaderRewritePlan raise Hdf5Error {
  let reader = Reader::at(bytes, offset)
  let first = reader.read_u8()
  if first == b'\x01' {
    let _reserved = reader.read_u8()
    let _total_messages = reader.read_u16_le()
    let _reference_count = reader.read_u32_le()
    let header_size = reader.read_u32_le().reinterpret_as_int()
    let _padding = reader.read_u32_le()
    guard header_size >= 0 else {
      raise InvalidField("negative object header size")
    }
    let body_start = reader.position()
    guard body_start.to_int64() + header_size.to_int64() + 4L <=
      bytes.length().to_int64() else {
      raise UnexpectedEof(body_start.to_int64())
    }
    guard header_size >= 8 + offset_size + length_size else {
      raise UnsupportedFeature(
        "object header has no room for a continuation message",
      )
    }
    {
      version: 1,
      offset,
      flags: 0,
      body_start,
      body_size: header_size,
      checksum_offset: -1,
      track_order: false,
    }
  } else if first == b'O' {
    guard reader.read_bytes(3) == b"HDR" else {
      raise InvalidField("expected OHDR signature")
    }
    guard reader.read_u8() == b'\x02' else {
      raise InvalidField("expected object header version 2")
    }
    let flags = reader.read_u8().to_int()
    if (flags & 0x20) != 0 {
      reader.skip(16)
    }
    if (flags & 0x10) != 0 {
      reader.skip(4)
    }
    let chunk_size = reader.read_uint_le(1 << (flags & 0x03))
    guard chunk_size <= 0x7FFFFFFFUL else {
      raise InvalidField("object header chunk size is too large")
    }
    let body_start = reader.position()
    let body_size = chunk_size.to_int()
    let checksum_offset = body_start + body_size
    guard checksum_offset.to_int64() + metadata_checksum_size.to_int64() <=
      bytes.length().to_int64() else {
      raise UnexpectedEof(checksum_offset.to_int64())
    }
    let tracked = (flags & 0x04) != 0
    let order_size = if tracked { 2 } else { 0 }
    guard body_size >= 4 + order_size + offset_size + length_size else {
      raise UnsupportedFeature(
        "object header has no room for a continuation message",
      )
    }
    {
      version: 2,
      offset,
      flags,
      body_start,
      body_size,
      checksum_offset,
      track_order: tracked,
    }
  } else {
    raise InvalidField("unknown object header version")
  }
}

///|
fn append_nil_padding(
  body : @buffer.Buffer,
  remaining : Int32,
  version : Int32,
  order_size : Int32,
) -> Int32 {
  let header_size = if version == 1 { 8 } else { 4 + order_size }
  let mut left = remaining
  let mut count = 0
  while left >= header_size {
    let raw_data = if left - header_size <= 65535 {
      left - header_size
    } else {
      65535
    }
    let data = if version == 1 { raw_data - raw_data % 8 } else { raw_data }
    if version == 1 {
      body.write_uint16_le(0U.to_uint16())
      body.write_uint16_le(data.to_uint16())
      body.write_byte(b'\x00')
      writer_write_zeros(body, 3)
    } else {
      body.write_byte(b'\x00')
      body.write_uint16_le(data.to_uint16())
      body.write_byte(b'\x00')
      if order_size == 2 {
        body.write_uint16_le(0U.to_uint16())
      }
    }
    writer_write_zeros(body, data)
    left = left - header_size - data
    count = count + 1
  }
  if left > 0 {
    writer_write_zeros(body, left)
  }
  count
}

///|
fn rewrite_initial_object_header(
  output : FixedArray[Byte],
  plan : ObjectHeaderRewritePlan,
  offset_size : Int32,
  length_size : Int32,
  continuation_address : UInt64,
  continuation_length : UInt64,
  tracking : Bool,
  new_message_count : Int32,
) -> Unit raise Hdf5Error {
  let order_size = if plan.version == 2 && tracking { 2 } else { 0 }
  let header_size = if plan.version == 1 { 8 } else { 4 + order_size }
  guard plan.body_size >= header_size + offset_size + length_size else {
    raise UnsupportedFeature(
      "object header has no room for a continuation message",
    )
  }
  guard editable_uint_fits_width(continuation_length, length_size) else {
    raise UnsupportedFeature("object header continuation is too large")
  }
  let body = @buffer.Buffer::Buffer(size_hint=plan.body_size)
  if plan.version == 1 {
    body.write_uint16_le(msg_object_continuation.to_uint16())
    body.write_uint16_le((offset_size + length_size).to_uint16())
    body.write_byte(b'\x00')
    writer_write_zeros(body, 3)
  } else {
    body.write_byte(msg_object_continuation.to_byte())
    body.write_uint16_le((offset_size + length_size).to_uint16())
    body.write_byte(b'\x00')
    if order_size == 2 {
      body.write_uint16_le(0U.to_uint16())
    }
  }
  write_uint_width(body, continuation_address, offset_size)
  write_uint_width(body, continuation_length, length_size)
  let nil_count = append_nil_padding(
    body,
    plan.body_size - header_size - offset_size - length_size,
    plan.version,
    order_size,
  )
  let encoded = body.to_bytes()
  guard encoded.length() == plan.body_size else {
    raise InvalidField("object header rewrite size mismatch")
  }
  if plan.version == 2 {
    let flags = if tracking { plan.flags | 0x0C } else { plan.flags & 0xF3 }
    patch_little_endian_uint(
      output,
      plan.offset + 5,
      1,
      flags.to_uint64(),
      "object header flags",
    )
    patch_heap_output_bytes(output, plan.body_start, encoded)
    patch_metadata_checksum_in_place(output, plan.offset, plan.checksum_offset)
  } else {
    patch_heap_output_bytes(output, plan.body_start, encoded)
    patch_little_endian_uint(
      output,
      plan.offset + 2,
      2,
      (new_message_count + nil_count + 1).to_uint64(),
      "object header message count",
    )
  }
}

///|
/// One logical object-header message used while rebuilding an object header.
priv struct RebuiltObjectMessage {
  msg_type : Int32
  flags : Byte
  data : Bytes
  creation_order : UInt64
}

///|
/// Rewrites a version 1 object header in place as a version 2 header whose
/// initial chunk contains only a continuation message. This is needed when the
/// version 1 continuation message cannot consume an eight-byte-aligned body,
/// which happens when the address and length widths differ.
fn write_upgraded_v2_object_header(
  output : FixedArray[Byte],
  plan : ObjectHeaderRewritePlan,
  offset_size : Int32,
  length_size : Int32,
  continuation_address : UInt64,
  continuation_length : UInt64,
  tracking : Bool,
) -> Unit raise Hdf5Error {
  let order_size = if tracking { 2 } else { 0 }
  let chunk_size = 4 + order_size + offset_size + length_size
  guard chunk_size <= 255 else {
    raise UnsupportedFeature("object header continuation message is too large")
  }
  guard editable_uint_fits_width(continuation_length, length_size) else {
    raise UnsupportedFeature("object header continuation is too large")
  }
  let total_size = 7 + chunk_size + 4
  let capacity = 16 + plan.body_size
  guard total_size <= capacity else {
    raise UnsupportedFeature("object header has no room for a version 2 header")
  }
  let buffer = @buffer.Buffer::Buffer(size_hint=capacity)
  writer_write_bytes(buffer, b"OHDR")
  buffer.write_byte(b'\x02')
  buffer.write_byte(if tracking { b'\x0c' } else { b'\x00' })
  buffer.write_byte(chunk_size.to_byte())
  buffer.write_byte(msg_object_continuation.to_byte())
  buffer.write_uint16_le((offset_size + length_size).to_uint16())
  buffer.write_byte(b'\x00')
  if tracking {
    buffer.write_uint16_le(0U.to_uint16())
  }
  write_uint_width(buffer, continuation_address, offset_size)
  write_uint_width(buffer, continuation_length, length_size)
  let checksum = metadata_checksum(buffer.to_bytes(), 0, buffer.length())
  buffer.write_uint_le(checksum)
  writer_write_zeros(buffer, capacity - total_size)
  patch_heap_output_bytes(output, plan.offset, buffer.to_bytes())
}

///|
/// Replaces selected messages in an object header with a rebuilt message set.
/// The new messages are encoded with the same object-header order size as the
/// copied messages.
fn Hdf5File::write_rebuilt_object_messages(
  self : Hdf5File,
  address : UInt64,
  header : ObjectHeader,
  replaced_types : Array[Int32],
  new_messages : Array[RebuiltObjectMessage],
  tracking : Bool,
  tail : @buffer.Buffer,
) -> Bytes raise Hdf5Error {
  let release = self.rebuilt_message_release_sections(header, replaced_types)
  let edit = self.begin_metadata_edit(release, self.bytes.to_fixedarray(), tail)
  self.write_rebuilt_object_messages_in_edit(
    address, header, replaced_types, new_messages, tracking, edit,
  )
}

///|
/// Replaces selected messages using an existing metadata transaction so dense
/// storage and the continuation chunk can consume the same released extents.
fn Hdf5File::write_rebuilt_object_messages_in_edit(
  self : Hdf5File,
  address : UInt64,
  header : ObjectHeader,
  replaced_types : Array[Int32],
  new_messages : Array[RebuiltObjectMessage],
  tracking : Bool,
  edit : MetadataEdit,
) -> Bytes raise Hdf5Error {
  let old_heap_refs : Array[UInt64] = []
  self.object_global_heap_refs(header, old_heap_refs) catch {
    _ => ()
  }
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  let header_offset = address_to_offset(address, self.superblock.base_address)
  let plan = object_header_rewrite_plan(
    self.bytes,
    header_offset,
    offset_size,
    length_size,
  )
  let v1_remainder = plan.body_size - (8 + offset_size + length_size)
  let upgrade = plan.version == 1 && v1_remainder % 8 != 0
  let output_version = if upgrade { 2 } else { plan.version }
  let order_size = if output_version == 2 && tracking { 2 } else { 0 }
  let messages : Array[RebuiltObjectMessage] = []
  for message in header.messages {
    if message.msg_type == _msg_nil ||
      message.msg_type == msg_object_continuation ||
      replaced_types.contains(message.msg_type) {
      continue
    }
    messages.push({
      msg_type: message.msg_type,
      flags: message.flags,
      data: message.data,
      creation_order: 0UL,
    })
  }
  for message in new_messages {
    messages.push(message)
  }
  let encoded : Array[Bytes] = []
  let mut message_bytes = 0
  for message in messages {
    let bytes = encode_edit_message(
      output_version,
      order_size,
      message.msg_type,
      message.flags,
      message.data,
      message.creation_order,
    )
    message_bytes = message_bytes + bytes.length()
    encoded.push(bytes)
  }
  let chunk = @buffer.Buffer::Buffer(
    size_hint=message_bytes + (if output_version == 1 { 0 } else { 8 }),
  )
  if output_version == 1 {
    for message in encoded {
      writer_write_bytes(chunk, message)
    }
  } else {
    writer_write_bytes(chunk, b"OCHK")
    for message in encoded {
      writer_write_bytes(chunk, message)
    }
    chunk.write_uint_le(metadata_checksum(chunk.to_bytes(), 0, chunk.length()))
  }
  let chunk_bytes = chunk.to_bytes()
  guard editable_uint_fits_width(chunk_bytes.length().to_uint64(), length_size) else {
    raise UnsupportedFeature("object header continuation is too large")
  }
  let continuation_address = edit.place(
    self, chunk_bytes, "append object header continuation",
  )
  if upgrade {
    write_upgraded_v2_object_header(
      edit.output,
      plan,
      offset_size,
      length_size,
      continuation_address,
      chunk_bytes.length().to_uint64(),
      tracking,
    )
  } else {
    rewrite_initial_object_header(
      edit.output,
      plan,
      offset_size,
      length_size,
      continuation_address,
      chunk_bytes.length().to_uint64(),
      tracking,
      messages.length(),
    )
  }
  let edited = Hdf5File::parse(self.finish_metadata_edit(edit))
  edited.release_unreferenced_object_heaps(old_heap_refs)
}

///|
/// Rebuilds all attributes of an object into compact or dense storage and
/// replaces the object's initial header chunk with a continuation. Existing
/// non-attribute messages are copied into the new continuation chunk.
fn Hdf5File::write_rebuilt_attributes(
  self : Hdf5File,
  address : UInt64,
  header : ObjectHeader,
  attributes : Array[EditableAttribute],
  tail : @buffer.Buffer,
) -> Bytes raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  let length_size = self.superblock.length_size
  let metadata_filters = self.editable_dense_attribute_filters(header)
  let header_offset = address_to_offset(address, self.superblock.base_address)
  let plan = object_header_rewrite_plan(
    self.bytes,
    header_offset,
    offset_size,
    length_size,
  )
  guard attributes.length() <= 65535 else {
    raise InvalidArgument("too many attributes for one object")
  }
  let mut max_creation_order = 0UL
  for attribute in attributes {
    if attribute.creation_order > max_creation_order {
      max_creation_order = attribute.creation_order
    }
  }
  guard max_creation_order <= 65535UL else {
    raise InvalidField("attribute creation order exceeds the file format")
  }
  let dense = attributes.length() > writer_dense_threshold
  let (preferred_heap, preferred_name, preferred_order) = self.dense_attribute_component_spans(
    header,
  )
  let replaced_types = [
    _msg_nil, msg_object_continuation, msg_attribute_info, msg_attribute,
  ]
  let release = self.rebuilt_message_release_sections(header, replaced_types)
  let edit = self.begin_metadata_edit(release, self.bytes.to_fixedarray(), tail)
  if !dense {
    for attribute in attributes {
      let encoded_size = if plan.version == 1 {
        round_up_to_eight(attribute.data.length())
      } else {
        attribute.data.length()
      }
      guard encoded_size <= 65535 else {
        raise UnsupportedFeature(
          "attribute message is too large for compact storage",
        )
      }
    }
  }
  let mut dense_addresses : (UInt64, UInt64, UInt64)? = None
  if dense {
    let entries : Array[WritableDenseHeapEntry] = []
    for attribute in attributes {
      entries.push({
        name: attribute.name,
        hash: writer_name_hash(attribute.name),
        data: attribute.data,
        creation_order: attribute.creation_order,
        flags: attribute.flags,
        shared_id: None,
      })
    }
    let provisional_offset = next_aligned_tail_start(
      self.bytes.length(),
      tail.length(),
      "append dense attribute metadata",
    )
    let provisional_address = file_offset_to_stored_address(
      provisional_offset,
      self.superblock.base_address,
    )
    let (sized_heap, sized_index, sized_order) = encode_editable_dense_storage(
      entries,
      provisional_address,
      offset_size,
      length_size,
      metadata_filters=metadata_filters.filters,
      encoded_filters=metadata_filters.encoded,
    )
    let heap_size = sized_heap.length().to_uint64()
    let index_size = sized_index.length().to_uint64()
    let order_size = sized_order.length().to_uint64()
    let heap_reuse = edit.reuse_preferred(preferred_heap, heap_size, 8UL)
    let index_reuse = edit.reuse_preferred(preferred_name, index_size, 1UL)
    let order_reuse = edit.reuse_preferred(preferred_order, order_size, 1UL)
    let mut planned_tail = tail.length()
    let heap_address = match heap_reuse {
      Some(address) => address
      None => {
        let (address, next) = plan_metadata_append(
          self, planned_tail, heap_size, "append dense attribute heap",
        )
        planned_tail = next
        address
      }
    }
    let index_address = match index_reuse {
      Some(address) => address
      None => {
        let (address, next) = plan_metadata_append(
          self, planned_tail, index_size, "append dense attribute name index",
        )
        planned_tail = next
        address
      }
    }
    let order_address = match order_reuse {
      Some(address) => address
      None => {
        let (address, _next) = plan_metadata_append(
          self, planned_tail, order_size, "append dense attribute order index",
        )
        address
      }
    }
    let (heap_bytes, index_bytes, order_bytes) = encode_editable_dense_storage(
      entries,
      heap_address,
      offset_size,
      length_size,
      metadata_filters=metadata_filters.filters,
      encoded_filters=metadata_filters.encoded,
      name_index_address=Some(index_address),
      order_index_address=Some(order_address),
    )
    guard heap_bytes.length() == sized_heap.length() &&
      index_bytes.length() == sized_index.length() &&
      order_bytes.length() == sized_order.length() else {
      raise InvalidField(
        "dense attribute metadata size changed after placement",
      )
    }
    match heap_reuse {
      Some(address) => edit.patch(self, address, heap_bytes)
      None =>
        edit.append_planned(
          self, heap_address, heap_bytes, "dense attribute heap",
        )
    }
    match index_reuse {
      Some(address) => edit.patch(self, address, index_bytes)
      None =>
        edit.append_planned(
          self, index_address, index_bytes, "dense attribute name index",
        )
    }
    match order_reuse {
      Some(address) => edit.patch(self, address, order_bytes)
      None =>
        edit.append_planned(
          self, order_address, order_bytes, "dense attribute order index",
        )
    }
    dense_addresses = Some((heap_address, index_address, order_address))
  }
  let tracking = plan.track_order || dense
  let new_messages : Array[RebuiltObjectMessage] = []
  if attributes.length() > 0 {
    match dense_addresses {
      Some((heap_address, index_address, order_address)) =>
        new_messages.push({
          msg_type: msg_attribute_info,
          flags: b'\x00',
          data: encode_dense_attribute_info(
            offset_size, max_creation_order, heap_address, index_address, order_address,
          ),
          creation_order: 0UL,
        })
      None => {
        new_messages.push({
          msg_type: msg_attribute_info,
          flags: b'\x00',
          data: encode_editable_compact_attribute_info(
            offset_size, tracking, max_creation_order,
          ),
          creation_order: 0UL,
        })
        for attribute in attributes {
          new_messages.push({
            msg_type: msg_attribute,
            flags: attribute.flags,
            data: attribute.data,
            creation_order: attribute.creation_order,
          })
        }
      }
    }
  }
  self.write_rebuilt_object_messages_in_edit(
    address, header, replaced_types, new_messages, tracking, edit,
  )
}

///|
/// Adds a new attribute to an existing group, dataset or committed datatype.
/// Fixed-size values and variable-length UTF-8 strings or sequences are
/// supported. Storage automatically switches between compact and dense forms
/// at the same threshold used by the writer.
fn Hdf5File::add_attribute_with_dataspace(
  self : Hdf5File,
  path : String,
  name : String,
  dimensions : Array[UInt64],
  dataspace_kind : DataspaceKind,
  values : Hdf5WriteValues,
) -> Bytes raise Hdf5Error {
  guard self.source is None else {
    raise InvalidArgument("attribute editing requires a bytes-backed Hdf5File")
  }
  validate_editable_attribute_name(name)
  let node = self.resolve(path)
  let header = self.object_header_at(node.address)
  let attributes = self.editable_attributes(header)
  guard editable_attribute_index(attributes, name) is None else {
    raise InvalidArgument("attribute name already exists: " + name)
  }
  let mut creation_order = 0UL
  for attribute in attributes {
    if attribute.creation_order >= creation_order {
      creation_order = attribute.creation_order + 1UL
    }
  }
  guard creation_order <= 65535UL else {
    raise InvalidField("attribute creation order exceeds the file format")
  }
  let tail = @buffer.Buffer::Buffer()
  let reference_address_size = self.superblock.offset_size
  let has_references = attribute_values_contain_reference(values)
  let objects = if has_references {
    self.editable_reference_objects()
  } else {
    []
  }
  let reference_attributes : Array[WritableAttribute] = []
  let external_references : Array[WritableExternalReference] = []
  if has_references {
    match values {
      StructuredValues(datatype, items) =>
        for item in items {
          self.collect_editable_attribute_references(
            datatype, item, reference_attributes,
          )
        }
      _ => ()
    }
  }
  let regions : Array[Bytes] = []
  if has_references {
    match values {
      StructuredValues(datatype, items) =>
        for item in items {
          collect_heap_regions(
            regions,
            datatype,
            item,
            objects,
            reference_attributes,
            reference_address_size~,
            external_sources=self.external_sources,
            custom_filters=self.custom_filters,
            external_references~,
          )
        }
      _ => ()
    }
  }
  let region_address = if regions.length() > 0 {
    let heap_payload = encode_heap_objects(regions)
    let heap_offset = append_aligned_bytes_to_tail(
      tail,
      self.bytes.length(),
      heap_payload,
      "append an attribute region-reference heap",
    )
    file_offset_to_stored_address(heap_offset, self.superblock.base_address)
  } else {
    0UL
  }
  let initial_heap = editable_values_heap(
    values, objects, reference_address_size, regions, region_address, external_references,
  )
  let heap_address = if initial_heap.strings.length() > 0 ||
    initial_heap.sequences.length() > 0 {
    let heap_payload = encode_global_heap(initial_heap)
    let heap_offset = append_aligned_bytes_to_tail(
      tail,
      self.bytes.length(),
      heap_payload,
      "append an attribute global heap",
    )
    file_offset_to_stored_address(heap_offset, self.superblock.base_address)
  } else {
    0UL
  }
  let heap = {
    address: heap_address,
    region_address,
    strings: initial_heap.strings,
    regions: initial_heap.regions,
    sequences: initial_heap.sequences,
    external_references: initial_heap.external_references,
  }
  let data = encode_new_attribute_message(
    name, dimensions, dataspace_kind, values, heap, objects, reference_address_size,
  )
  attributes.push({ name, creation_order, flags: b'\x00', data, })
  self.write_rebuilt_attributes(node.address, header, attributes, tail)
}

///|
/// Adds a new attribute to an existing group, dataset or committed datatype.
/// Fixed-size values and variable-length UTF-8 strings or sequences are
/// supported. Storage automatically switches between compact and dense forms
/// at the same threshold used by the writer. Empty dimensions denote a scalar
/// dataspace.
pub fn Hdf5File::add_attribute(
  self : Hdf5File,
  path : String,
  name : String,
  dimensions : Array[UInt64],
  values : Hdf5WriteValues,
) -> Bytes raise Hdf5Error {
  self.add_attribute_with_dataspace(
    path,
    name,
    dimensions,
    if dimensions.length() == 0 {
      Scalar
    } else {
      Simple
    },
    values,
  )
}

///|
/// Adds a null-dataspace attribute to an existing object and returns the
/// rebuilt file image. The attribute retains its datatype but has no shape or
/// payload.
pub fn Hdf5File::add_null_attribute(
  self : Hdf5File,
  path : String,
  name : String,
  datatype : Datatype,
) -> Bytes raise Hdf5Error {
  self.add_attribute_with_dataspace(
    path,
    name,
    [],
    Null,
    StructuredValues(datatype, []),
  )
}

///|
/// Deletes an attribute and rebuilds the object's compact or dense storage.
pub fn Hdf5File::delete_attribute(
  self : Hdf5File,
  path : String,
  name : String,
) -> Bytes raise Hdf5Error {
  guard self.source is None else {
    raise InvalidArgument("attribute editing requires a bytes-backed Hdf5File")
  }
  let node = self.resolve(path)
  let header = self.object_header_at(node.address)
  let attributes = self.editable_attributes(header)
  let index = match editable_attribute_index(attributes, name) {
    Some(index) => index
    None => raise InvalidArgument("attribute does not exist: " + name)
  }
  let rebuilt : Array[EditableAttribute] = []
  for position in 0..<attributes.length() {
    if position != index {
      rebuilt.push(attributes[position])
    }
  }
  self.write_rebuilt_attributes(
    node.address,
    header,
    rebuilt,
    @buffer.Buffer::Buffer(),
  )
}

///|
/// Renames an attribute while preserving its datatype, dataspace, value and
/// creation order. Compact/dense storage is rebuilt consistently.
pub fn Hdf5File::rename_attribute(
  self : Hdf5File,
  path : String,
  old_name : String,
  new_name : String,
) -> Bytes raise Hdf5Error {
  guard self.source is None else {
    raise InvalidArgument("attribute editing requires a bytes-backed Hdf5File")
  }
  validate_editable_attribute_name(new_name)
  let node = self.resolve(path)
  let header = self.object_header_at(node.address)
  let attributes = self.editable_attributes(header)
  let index = match editable_attribute_index(attributes, old_name) {
    Some(index) => index
    None => raise InvalidArgument("attribute does not exist: " + old_name)
  }
  if old_name == new_name {
    return self.bytes
  }
  guard editable_attribute_index(attributes, new_name) is None else {
    raise InvalidArgument("attribute name already exists: " + new_name)
  }
  attributes[index] = {
    name: new_name,
    creation_order: attributes[index].creation_order,
    flags: attributes[index].flags,
    data: rewrite_attribute_name(attributes[index].data, new_name),
  }
  self.write_rebuilt_attributes(
    node.address,
    header,
    attributes,
    @buffer.Buffer::Buffer(),
  )
}
