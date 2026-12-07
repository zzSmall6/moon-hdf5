///|
/// Reserves raw-data space in new files and records it in a persistent
/// free-space manager. Zero disables the option (the default).
/// Reserved bytes are zero-filled by the sink. When a page size is configured,
/// the reserve is recorded in the paged DRAW or generic large manager instead.
/// Shared-message output must be disabled when a reserve is enabled.
pub fn Hdf5Writer::set_file_space_reserve(
  self : Hdf5Writer,
  bytes : Int32,
) -> Unit raise Hdf5Error {
  guard bytes >= 0 && bytes <= 0x7FFFFFFF - 512 else {
    raise InvalidArgument("raw file-space reserve is out of range")
  }
  self.raw_space_reserve = bytes
}

///|
/// Selects the persistent paged file-space strategy for new files. The page
/// size must be zero or a power of two from 512 bytes through 1 GiB. Zero
/// restores the aggregate strategy. Without a reserve, the file records paged
/// settings but does not install a free-space manager. Shared-message output
/// must be disabled while paged settings are active.
pub fn Hdf5Writer::set_file_space_page_size(
  self : Hdf5Writer,
  bytes : Int32,
) -> Unit raise Hdf5Error {
  guard bytes == 0 ||
    (bytes >= 512 && bytes <= 1073741824 && (bytes & (bytes - 1)) == 0) else {
    raise InvalidArgument(
      "file-space page size must be zero or a power of two from 512 bytes through 1 GiB",
    )
  }
  self.file_space_page_size = bytes
}

///|
fn encode_reserved_space_sections(
  manager_address : UInt64,
  address : UInt64,
  size : UInt64,
  section_type : Int32,
) -> Bytes {
  let buffer = @buffer.Buffer::Buffer()
  buffer.write_bytes(b"FSSE\x00")
  buffer.write_uint64_le(manager_address)
  buffer.write_byte(b'\x01')
  buffer.write_uint64_le(size)
  buffer.write_uint64_le(address)
  buffer.write_byte(section_type.to_byte())
  buffer.write_uint_le(metadata_checksum(buffer.to_bytes(), 0, buffer.length()))
  buffer.to_bytes()
}

///|
fn encode_reserved_space_header(
  size : UInt64,
  section_address : UInt64,
  section_size : UInt64,
) -> Bytes {
  let buffer = @buffer.Buffer::Buffer()
  buffer.write_bytes(b"FSHD\x00\x01")
  for value in [size, 1UL, 1UL, 0UL] {
    buffer.write_uint64_le(value)
  }
  for value in [3, 80, 120, 63] {
    buffer.write_uint16_le(value.to_uint16())
  }
  buffer.write_uint64_le(0x7FFFFFFFFFFFFFFFUL)
  buffer.write_uint64_le(section_address)
  buffer.write_uint64_le(section_size)
  buffer.write_uint64_le(section_size)
  buffer.write_uint_le(metadata_checksum(buffer.to_bytes(), 0, buffer.length()))
  buffer.to_bytes()
}

///|
fn encode_reserved_space_extension(
  address : UInt64,
  manager_address : UInt64?,
  manager_slot : Int32,
  page_size : Int32,
  allocation_end : UInt64,
) -> Bytes raise Hdf5Error {
  let settings = @buffer.Buffer::Buffer()
  settings.write_byte(b'\x01')
  settings.write_byte(if page_size > 0 { b'\x01' } else { b'\x00' })
  settings.write_byte(b'\x01')
  settings.write_uint64_le(1UL)
  settings.write_uint64_le(
    if page_size > 0 {
      page_size.to_uint64()
    } else {
      4096UL
    },
  )
  settings.write_uint16_le(10)
  settings.write_uint64_le(allocation_end)
  for index in 0..<12 {
    settings.write_uint64_le(
      match manager_address {
        Some(manager) if index == manager_slot => manager
        _ => undefined_address
      },
    )
  }
  let payload = @buffer.Buffer::Buffer()
  write_header_message(payload, 0x17, settings.to_bytes())
  encode_object_header(payload.to_bytes(), address)
}

///|
fn Hdf5Writer::write_file_space_extension(
  self : Hdf5Writer,
  sink : &Hdf5Sink,
  start : Int32,
) -> (UInt64, Int32) raise Hdf5Error {
  let page_size = self.file_space_page_size
  let reserve_start = if page_size > 0 {
    (start.to_int64() + page_size.to_int64() - 1L) /
    page_size.to_int64() *
    page_size.to_int64()
  } else {
    start.to_int64()
  }
  let reserve_end = reserve_start + self.raw_space_reserve.to_int64()
  let metadata_limit = 0x7FFFFFFFL - 512L - self.user_block_size.to_int64()
  guard reserve_start >= start.to_int64() && reserve_end <= metadata_limit else {
    raise UnsupportedFeature("file is too large to reserve raw storage")
  }
  let reserve_start = reserve_start.to_int()
  let reserve_end = reserve_end.to_int()
  let paged = page_size > 0
  let has_reserve = self.raw_space_reserve > 0
  let small = paged && self.raw_space_reserve < page_size
  let manager_slot = if small { 2 } else if paged { 6 } else { 2 }
  let section_type = if small { 1 } else if paged { 2 } else { 0 }
  let manager = if has_reserve {
    writer_align(reserve_end)
  } else {
    reserve_end
  }
  let sections = if has_reserve { writer_align(manager + 82) } else { manager }
  let section_image = if !has_reserve {
    b""
  } else {
    encode_reserved_space_sections(
      manager.to_uint64(),
      reserve_start.to_uint64(),
      self.raw_space_reserve.to_uint64(),
      section_type,
    )
  }
  let extension = if has_reserve {
    writer_align(sections + section_image.length())
  } else {
    writer_align(reserve_end)
  }
  let allocation_end = if !has_reserve {
    extension.to_uint64()
  } else {
    reserve_end.to_uint64()
  }
  let extension_image = encode_reserved_space_extension(
    extension.to_uint64(),
    if has_reserve {
      Some(manager.to_uint64())
    } else {
      None
    },
    manager_slot,
    page_size,
    allocation_end,
  )
  let end = writer_align(extension + extension_image.length())
  guard end.to_int64() <= metadata_limit else {
    raise UnsupportedFeature("file-space metadata exceeds the writer limit")
  }
  if has_reserve {
    writer_sink_write_at(
      sink,
      self.user_block_size,
      manager.to_uint64(),
      encode_reserved_space_header(
        self.raw_space_reserve.to_uint64(),
        sections.to_uint64(),
        section_image.length().to_uint64(),
      ),
    )
    writer_sink_write_at(
      sink,
      self.user_block_size,
      sections.to_uint64(),
      section_image,
    )
  }
  writer_sink_write_at(
    sink,
    self.user_block_size,
    extension.to_uint64(),
    extension_image,
  )
  (extension.to_uint64(), end)
}
