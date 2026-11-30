///|
fn writer_shared_list_capacity(count : Int32) -> Int32 {
  if count > 65527 {
    65535
  } else {
    count + 8
  }
}

///|
fn writer_shared_list_size(count : Int32) -> Int32 {
  8 + 17 * writer_shared_list_capacity(count)
}

///|
fn encode_writer_shared_list(
  shared : WritableSharedMetadata,
  heap : WritableSharedHeap,
  ids : Array[Bytes],
) -> Bytes raise Hdf5Error {
  let buffer = @buffer.Buffer::Buffer()
  buffer.write_bytes(b"SMLI")
  let message_type = if heap.message_types == 1 << 5 {
    5
  } else if heap.message_types == 1 << 11 {
    11
  } else {
    12
  }
  for index in 0..<heap.messages.length() {
    let message = heap.messages[index]
    let mut references = 0U
    if message_type == 5 {
      for entry in shared.fills {
        if entry.data == message {
          references = references + 1U
        }
      }
    } else if message_type == 11 {
      for entry in shared.filters {
        if entry.data == message {
          references = references + 1U
        }
      }
    } else {
      for entry in shared.attributes {
        if entry.data == message {
          references = references + 1U
        }
      }
    }
    guard references > 0U && ids[index].length() == 8 else {
      raise InvalidField(
        "shared message index has invalid references or heap ID",
      )
    }
    buffer.write_byte(b'\x00')
    buffer.write_uint_le(
      checksum_lookup3(
        message,
        0,
        message.length(),
        -1,
        0,
        message_type.reinterpret_as_uint(),
      ),
    )
    buffer.write_uint_le(references)
    writer_write_bytes(buffer, ids[index])
  }
  buffer.write_uint_le(metadata_checksum(buffer.to_bytes(), 0, buffer.length()))
  writer_write_zeros(
    buffer,
    writer_shared_list_size(heap.messages.length()) - buffer.length(),
  )
  buffer.to_bytes()
}
