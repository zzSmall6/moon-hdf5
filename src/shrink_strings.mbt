///|
fn shrink_supported_vlen(datatype : Datatype) -> Bool {
  datatype.class == 9 &&
  (
    datatype.vlen_is_string ||
    (
      datatype.base_types.length() == 1 &&
      datatype.base_types[0].size > 0 &&
      !datatype_contains_vlen(datatype.base_types[0]) &&
      !datatype_contains_reference(datatype.base_types[0])
    )
  )
}

///|
fn Hdf5File::clone_shrunk_vlen_chunk(
  self : Hdf5File,
  chunk : FixedArray[Byte],
  datatype : Datatype,
  tail : @buffer.Buffer,
) -> Unit raise Hdf5Error {
  let description = if datatype.vlen_is_string { "string" } else { "sequence" }
  let element_size = if datatype.vlen_is_string {
    1
  } else {
    datatype.base_types[0].size
  }
  let mut element = 0
  let count = chunk.length() / datatype.size
  while element < count {
    let objects : Array[Bytes] = []
    let positions : Array[Int32] = []
    while element < count && objects.length() < 65535 {
      let start = element * datatype.size
      let descriptor = chunk.unsafe_reinterpret_as_bytes()
      let length = read_uint_at(descriptor, start, 4, true)
      if length > 0UL {
        guard length <= 0x7FFFFFFFUL / element_size.to_uint64() else {
          raise InvalidField("variable-length " + description + " is too large")
        }
        let byte_length = length.to_int() * element_size
        let address = read_uint_at(
          descriptor,
          start + 4,
          self.superblock.offset_size,
          true,
        )
        let index = read_uint_at(
          descriptor,
          start + 4 + self.superblock.offset_size,
          4,
          true,
        )
        guard index > 0UL && index <= 65535UL else {
          raise InvalidField(
            "variable-length " + description + " heap index is invalid",
          )
        }
        let data = read_global_heap_object(
          self.bytes,
          address,
          index.to_int(),
          self.superblock.offset_size,
          self.superblock.length_size,
          self.superblock.base_address,
        )
        guard data.length() >= byte_length else {
          raise InvalidField(
            "global heap " + description + " is shorter than declared length",
          )
        }
        if datatype.vlen_is_string {
          read_fixed_string_at(data, 0, byte_length, 1, datatype.string_charset)
          |> ignore
        }
        objects.push(Reader::new(data).read_bytes(byte_length))
        positions.push(start)
      } else {
        for byte_index in 0..<datatype.size {
          chunk[start + byte_index] = b'\x00'
        }
      }
      element = element + 1
    }
    if objects.is_empty() {
      continue
    }
    let heap = encode_patch_heap(objects, self.superblock.length_size)
    let offset = append_aligned_bytes_to_tail(
      tail,
      self.bytes.length(),
      heap.data,
      "append shrunk variable-length heap",
    )
    let address = file_offset_to_stored_address(
      offset,
      self.superblock.base_address,
    )
    for index in 0..<positions.length() {
      let start = positions[index]
      patch_little_endian_uint(
        chunk,
        start + 4,
        self.superblock.offset_size,
        address,
        "shrunk variable-length heap address",
      )
      patch_little_endian_uint(
        chunk,
        start + 4 + self.superblock.offset_size,
        4,
        (index + 1).to_uint64(),
        "shrunk variable-length heap index",
      )
    }
  }
}
