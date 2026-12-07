///|
fn shrink_supported_heap(datatype : Datatype) -> Bool {
  datatype_contains_vlen(datatype) || datatype_contains_reference(datatype)
}

///|
priv struct ShrinkHeapBatch {
  tail : @buffer.Buffer
  file_length : Int32
  length_size : Int32
  base_address : UInt64
  purpose : String
  objects : Array[Bytes]
  mut collection_start : UInt64
  mut collection_address : UInt64
}

///|
fn shrink_heap_batch_flush(batch : ShrinkHeapBatch) -> Unit raise Hdf5Error {
  if batch.objects.is_empty() {
    return
  }
  let encoded = encode_patch_heap(batch.objects, batch.length_size)
  let start = append_aligned_bytes_to_tail(
    batch.tail,
    batch.file_length,
    encoded.data,
    batch.purpose,
  )
  guard start == batch.collection_start else {
    raise InvalidField("shrunk heap collection address changed while encoding")
  }
  batch.objects.clear()
  batch.collection_start = 0UL
  batch.collection_address = 0UL
}

///|
fn shrink_heap_batch_add(
  batch : ShrinkHeapBatch,
  payload : Bytes,
) -> (UInt64, UInt32) raise Hdf5Error {
  guard payload.length() > 0 else {
    raise InvalidField("empty heap objects must use a null descriptor")
  }
  if batch.objects.length() >= 65535 {
    shrink_heap_batch_flush(batch)
  }
  if batch.objects.is_empty() {
    batch.collection_start = next_aligned_tail_start(
      batch.file_length,
      batch.tail.length(),
      batch.purpose,
    )
    batch.collection_address = file_offset_to_stored_address(
      batch.collection_start,
      batch.base_address,
    )
  }
  let index = batch.objects.length() + 1
  batch.objects.push(payload)
  (batch.collection_address, index.reinterpret_as_uint())
}

///|
fn Hdf5File::clone_shrunk_heap_value(
  self : Hdf5File,
  data : FixedArray[Byte],
  offset : Int32,
  datatype : Datatype,
  batch : ShrinkHeapBatch,
  depth : Int32,
) -> Unit raise Hdf5Error {
  guard depth < 16 else {
    raise UnsupportedFeature("nested heap-backed datatype is too deep")
  }
  match datatype.class {
    6 =>
      for compound_member in datatype.compound_members {
        self.clone_shrunk_heap_value(
          data,
          offset + compound_member.offset,
          compound_member.datatype,
          batch,
          depth + 1,
        )
      }
    7 => self.clone_shrunk_reference_value(data, offset, datatype, batch)
    9 => self.clone_shrunk_vlen_value(data, offset, datatype, batch, depth)
    10 => {
      guard datatype.base_types.length() == 1 &&
        datatype.base_types[0].size > 0 &&
        datatype.size % datatype.base_types[0].size == 0 else {
        raise InvalidField("array datatype is missing its base type")
      }
      let base = datatype.base_types[0]
      for index in 0..<(datatype.size / base.size) {
        self.clone_shrunk_heap_value(
          data,
          offset + index * base.size,
          base,
          batch,
          depth + 1,
        )
      }
    }
    _ => ()
  }
}

///|
fn Hdf5File::clone_shrunk_vlen_value(
  self : Hdf5File,
  data : FixedArray[Byte],
  offset : Int32,
  datatype : Datatype,
  batch : ShrinkHeapBatch,
  depth : Int32,
) -> Unit raise Hdf5Error {
  let description = if datatype.vlen_is_string { "string" } else { "sequence" }
  let descriptor_size = 8 + self.superblock.offset_size
  guard datatype.size == descriptor_size else {
    raise UnsupportedFeature(
      "variable-length descriptor width is not supported",
    )
  }
  let descriptor = data.unsafe_reinterpret_as_bytes()
  let declared = read_uint_at(descriptor, offset, 4, true)
  guard declared <= 0x7FFFFFFFUL else {
    raise InvalidField("variable-length " + description + " is too large")
  }
  if declared == 0UL {
    for byte_index in 0..<datatype.size {
      data[offset + byte_index] = b'\x00'
    }
    return
  }
  let old_address = read_uint_at(
    descriptor,
    offset + 4,
    self.superblock.offset_size,
    true,
  )
  let index = read_uint_at(
    descriptor,
    offset + 4 + self.superblock.offset_size,
    4,
    true,
  )
  guard index > 0UL && index <= 65535UL else {
    raise InvalidField(
      "variable-length " + description + " heap index is invalid",
    )
  }
  let heap_data = read_global_heap_object(
    self.bytes,
    old_address,
    index.to_int(),
    self.superblock.offset_size,
    self.superblock.length_size,
    self.superblock.base_address,
  )
  let payload = if datatype.vlen_is_string {
    let byte_length = declared.to_int()
    guard heap_data.length() >= byte_length else {
      raise InvalidField(
        "global heap string is shorter than its declared length",
      )
    }
    read_fixed_string_at(heap_data, 0, byte_length, 1, datatype.string_charset)
    |> ignore
    Reader::new(heap_data).read_bytes(byte_length)
  } else {
    guard datatype.base_types.length() == 1 && datatype.base_types[0].size > 0 else {
      raise InvalidField("variable-length datatype is missing its base type")
    }
    let base = datatype.base_types[0]
    guard declared <= 0x7FFFFFFFUL / base.size.to_uint64() else {
      raise InvalidField("variable-length sequence is too large")
    }
    let byte_length = declared.to_int() * base.size
    guard heap_data.length() >= byte_length else {
      raise InvalidField(
        "global heap sequence is shorter than its declared length",
      )
    }
    let nested = Reader::new(heap_data).read_bytes(byte_length).to_fixedarray()
    if datatype_contains_vlen(base) || datatype_contains_reference(base) {
      for element in 0..<declared.to_int() {
        self.clone_shrunk_heap_value(
          nested,
          element * base.size,
          base,
          batch,
          depth + 1,
        )
      }
    }
    nested.unsafe_reinterpret_as_bytes()
  }
  let (address, new_index) = shrink_heap_batch_add(batch, payload)
  patch_little_endian_uint(
    data,
    offset + 4,
    self.superblock.offset_size,
    address,
    "shrunk variable-length heap address",
  )
  patch_little_endian_uint(
    data,
    offset + 4 + self.superblock.offset_size,
    4,
    new_index.to_uint64(),
    "shrunk variable-length heap index",
  )
}

///|
fn Hdf5File::clone_shrunk_reference_value(
  self : Hdf5File,
  data : FixedArray[Byte],
  offset : Int32,
  datatype : Datatype,
  batch : ShrinkHeapBatch,
) -> Unit raise Hdf5Error {
  let offset_size = self.superblock.offset_size
  if datatype.version >= 4 {
    guard datatype.size == offset_size + 10 &&
      (
        datatype.reference_kind == 2 ||
        datatype.reference_kind == 3 ||
        datatype.reference_kind == 4
      ) else {
      raise UnsupportedFeature("unsupported version-4 reference datatype")
    }
    let descriptor = data.unsafe_reinterpret_as_bytes()
    let raw = copied_value_bytes(descriptor, offset, datatype.size)
    if reference_is_null(raw) {
      return
    }
    let kind = read_uint_at(descriptor, offset, 1, true).to_int()
    let flags = read_uint_at(descriptor, offset + 1, 1, true).to_int()
    guard (kind == 2 || kind == 3 || kind == 4) && (flags & 0xFE) == 0 else {
      raise InvalidField("invalid version-4 reference descriptor")
    }
    if kind == 2 && flags == 0 {
      return
    }
    let payload_size = read_uint_at(descriptor, offset + 2, 4, true)
    guard payload_size > 0UL && payload_size <= 0x7FFFFFFFUL else {
      raise InvalidField("invalid version-4 reference payload size")
    }
    let old_address = read_uint_at(descriptor, offset + 6, offset_size, true)
    let index = read_uint_at(descriptor, offset + 6 + offset_size, 4, true)
    guard index > 0UL && index <= 65535UL else {
      raise InvalidField("version-4 reference heap index is invalid")
    }
    let payload = read_global_heap_object(
      self.bytes,
      old_address,
      index.to_int(),
      offset_size,
      self.superblock.length_size,
      self.superblock.base_address,
    )
    guard payload.length().to_uint64() == payload_size else {
      raise InvalidField("version-4 reference payload size does not match")
    }
    let (address, new_index) = shrink_heap_batch_add(batch, payload)
    patch_little_endian_uint(
      data,
      offset + 6,
      offset_size,
      address,
      "shrunk version-4 reference heap address",
    )
    patch_little_endian_uint(
      data,
      offset + 6 + offset_size,
      4,
      new_index.to_uint64(),
      "shrunk version-4 reference heap index",
    )
  } else if datatype.reference_kind == 0 {
    guard datatype.size == offset_size else {
      raise UnsupportedFeature("legacy object reference has the wrong size")
    }
  } else if datatype.reference_kind == 1 {
    guard datatype.size == offset_size + 4 else {
      raise UnsupportedFeature("legacy region reference has the wrong size")
    }
    let descriptor = data.unsafe_reinterpret_as_bytes()
    let raw = copied_value_bytes(descriptor, offset, datatype.size)
    if reference_is_null(raw) {
      return
    }
    let old_address = read_uint_at(descriptor, offset, offset_size, true)
    let index = read_uint_at(descriptor, offset + offset_size, 4, true)
    guard index > 0UL && index <= 65535UL else {
      raise InvalidField("legacy region-reference heap index is invalid")
    }
    let payload = read_global_heap_object(
      self.bytes,
      old_address,
      index.to_int(),
      offset_size,
      self.superblock.length_size,
      self.superblock.base_address,
    )
    let (address, new_index) = shrink_heap_batch_add(batch, payload)
    patch_little_endian_uint(
      data, offset, offset_size, address, "shrunk legacy region-reference heap address",
    )
    patch_little_endian_uint(
      data,
      offset + offset_size,
      4,
      new_index.to_uint64(),
      "shrunk legacy region-reference heap index",
    )
  } else {
    raise UnsupportedFeature("unsupported reference datatype")
  }
}

///|
fn Hdf5File::clone_shrunk_heap_chunk(
  self : Hdf5File,
  chunk : FixedArray[Byte],
  datatype : Datatype,
  tail : @buffer.Buffer,
) -> Unit raise Hdf5Error {
  guard datatype.size > 0 && chunk.length() % datatype.size == 0 else {
    raise InvalidField("chunk size does not match its datatype")
  }
  let batch : ShrinkHeapBatch = {
    tail,
    file_length: self.bytes.length(),
    length_size: self.superblock.length_size,
    base_address: self.superblock.base_address,
    purpose: "append shrunk heap-backed values",
    objects: [],
    collection_start: 0UL,
    collection_address: 0UL,
  }
  for element in 0..<(chunk.length() / datatype.size) {
    self.clone_shrunk_heap_value(
      chunk,
      element * datatype.size,
      datatype,
      batch,
      0,
    )
  }
  shrink_heap_batch_flush(batch)
}
