///|
test "shared output includes complete list records with reference counts and seeded hashes" {
  let writer = Hdf5Writer::new()
  writer.set_fill_sharing(true)
  for path in ["/a", "/b", "/c"] {
    writer.add_dataset(
      path,
      [2UL],
      Int32Values([1, 2]),
      fill_value=Int32Values([-1]),
    )
  }
  let layout = assign_writable_addresses(
    writer,
    initial_writable_objects(writer),
  )
  let shared = layout.shared.unwrap()
  let bytes = writer.encode()
  for heap in shared.heaps {
    let start = heap.index_address.to_int()
    let list = Reader::at(bytes, start)
    assert_eq(list.read_bytes(4), b"SMLI")
    assert_eq(list.read_u8(), b'\x00')
    let hash = list.read_u32_le()
    assert_eq(
      hash,
      checksum_lookup3(
        heap.messages[0],
        0,
        heap.messages[0].length(),
        -1,
        0,
        5U,
      ),
    )
    assert_eq(list.read_u32_le(), 3U)
    assert_eq(list.read_bytes(8).length(), 8)
    verify_metadata_checksum(bytes, start, list.position(), "shared list")
  }
  let table = Reader::at(bytes, shared.table_address.to_int() + 4)
  assert_eq(table.read_u8(), b'\x00')
  assert_eq(table.read_u8(), b'\x00')
  table.skip(2)
  assert_eq(table.read_u32_le(), 0xFFFFFFFFU)
  assert_eq(table.read_u16_le().to_int(), writer_shared_list_capacity(1))
}

///|
test "dense group info records the next unused creation order" {
  let writer = Hdf5Writer::new()
  writer.add_dataset("/target", [1UL], Int32Values([42]))
  for index in 0..<16 {
    writer.add_soft_link("/", "alias_" + index.to_string(), "/target")
  }
  let file = Hdf5File::parse(writer.encode())
  let header = file.object_header_at(file.root_address())
  assert_true(header.first(0x0A) is Some(_))
  let info = Reader::new(header.first(msg_link_info).unwrap().data)
  info.skip(2)
  assert_eq(info.read_u64_le(), 17UL)
  let edited = Hdf5File::parse(file.add_soft_link("/", "added", "/target"))
  let info = Reader::new(
    edited.object_header_at(edited.root_address()).first(msg_link_info).unwrap().data,
  )
  info.skip(2)
  assert_eq(info.read_u64_le(), 18UL)
}
