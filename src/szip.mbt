///|
/// HDF5 SZIP filter parameters. The filter stores the options mask, block
/// size, bits per pixel, and pixels per scanline in this order.
priv struct SzipParameters {
  options_mask : UInt32
  pixels_per_block : Int32
  bits_per_pixel : Int32
  pixels_per_scanline : Int32
}

///|
fn szip_parameter(value : UInt32, name : String) -> Int32 raise Hdf5Error {
  guard value <= 0x7FFFFFFFU else {
    raise InvalidField("SZIP " + name + " is too large")
  }
  value.reinterpret_as_int()
}

///|
fn parse_szip_parameters(
  parameters : Array[UInt32],
) -> SzipParameters raise Hdf5Error {
  guard parameters.length() == 4 else {
    raise InvalidField("invalid SZIP filter parameter count")
  }
  let pixels_per_block = szip_parameter(parameters[1], "pixels per block")
  let bits_per_pixel = szip_parameter(parameters[2], "bits per pixel")
  let pixels_per_scanline = szip_parameter(parameters[3], "pixels per scanline")
  guard pixels_per_block > 0 &&
    pixels_per_block <= 32 &&
    pixels_per_block % 2 == 0 else {
    raise InvalidField("invalid SZIP pixels per block")
  }
  guard bits_per_pixel > 0 && (bits_per_pixel <= 32 || bits_per_pixel == 64) else {
    raise InvalidField("invalid SZIP bits per pixel")
  }
  guard pixels_per_scanline > 0 && pixels_per_scanline <= 4096 else {
    raise InvalidField("invalid SZIP pixels per scanline")
  }
  let mask = parameters[0]
  let nearest_neighbor = (mask & 32U) != 0U
  let entropy_coding = (mask & 4U) != 0U
  guard nearest_neighbor != entropy_coding else {
    raise InvalidField("SZIP requires exactly one coding mode")
  }
  { options_mask: mask, pixels_per_block, bits_per_pixel, pixels_per_scanline, }
}

///|
fn szip_uses_preprocessing(parameters : SzipParameters) -> Bool {
  (parameters.options_mask & 32U) != 0U
}

///|
fn szip_uses_msb_order(parameters : SzipParameters) -> Bool {
  (parameters.options_mask & 16U) != 0U
}

///|
fn szip_sample_width(bits_per_pixel : Int32) -> Int32 {
  if bits_per_pixel > 16 {
    4
  } else if bits_per_pixel > 8 {
    2
  } else {
    1
  }
}

///|
fn szip_identifier_length(bits_per_pixel : Int32) -> Int32 {
  if bits_per_pixel > 16 {
    5
  } else if bits_per_pixel > 8 {
    4
  } else {
    3
  }
}

///|
fn szip_pixels_per_scanline(
  chunk_elements : Int32,
  chunk_shape : Array[UInt32],
  pixels_per_block : Int32,
) -> Int32 raise Hdf5Error {
  guard chunk_elements > 0 &&
    pixels_per_block > 0 &&
    pixels_per_block <= 32 &&
    pixels_per_block % 2 == 0 else {
    raise InvalidField("invalid SZIP writer geometry")
  }
  let fastest = if chunk_shape.length() == 0 {
    chunk_elements
  } else {
    let dimension = chunk_shape[chunk_shape.length() - 1]
    guard dimension > 0U && dimension <= 0x7FFFFFFFU else {
      raise InvalidField("invalid SZIP fastest chunk dimension")
    }
    dimension.reinterpret_as_int()
  }
  let scanline = if fastest < pixels_per_block {
    guard chunk_elements >= pixels_per_block else {
      raise InvalidField("SZIP pixels per block exceed the chunk element count")
    }
    chunk_elements
  } else {
    fastest
  }
  let maximum = pixels_per_block * 128
  if maximum < scanline {
    maximum
  } else {
    scanline
  }
}

///|
fn szip_maximum_sample(bits_per_pixel : Int32) -> UInt32 {
  if bits_per_pixel >= 32 {
    0xFFFFFFFFU
  } else {
    (1U << bits_per_pixel) - 1U
  }
}

///|
fn szip_bytes_to_samples(
  data : Bytes,
  bits_per_pixel : Int32,
  little_endian : Bool,
) -> FixedArray[UInt32] raise Hdf5Error {
  let width = szip_sample_width(bits_per_pixel)
  guard data.length() % width == 0 else {
    raise InvalidField("SZIP input is not aligned to its sample width")
  }
  let count = data.length() / width
  let samples = FixedArray::make(count, 0U)
  for index in 0..<count {
    let offset = index * width
    let mut value = 0U
    for byte_index in 0..<width {
      let source = if little_endian {
        offset + byte_index
      } else {
        offset + width - 1 - byte_index
      }
      value = value | (data[source].to_uint() << (byte_index * 8))
    }
    samples[index] = value & szip_maximum_sample(bits_per_pixel)
  }
  samples
}

///|
fn szip_samples_to_bytes(
  samples : FixedArray[UInt32],
  bits_per_pixel : Int32,
  little_endian : Bool,
) -> FixedArray[Byte] {
  let width = szip_sample_width(bits_per_pixel)
  let output = FixedArray::make(samples.length() * width, b'\x00')
  for index in 0..<samples.length() {
    let value = samples[index] & szip_maximum_sample(bits_per_pixel)
    let offset = index * width
    for byte_index in 0..<width {
      let destination = if little_endian {
        offset + byte_index
      } else {
        offset + width - 1 - byte_index
      }
      output[destination] = ((value >> (byte_index * 8)) & 0xFFU).to_byte()
    }
  }
  output
}

///|
fn szip_interleave(
  data : Bytes,
  word_size : Int32,
) -> FixedArray[Byte] raise Hdf5Error {
  guard word_size > 0 && data.length() % word_size == 0 else {
    raise InvalidField("SZIP wordsize does not divide the input")
  }
  let words = data.length() / word_size
  let output = FixedArray::make(data.length(), b'\x00')
  for word in 0..<words {
    for byte_index in 0..<word_size {
      output[byte_index * words + word] = data[word * word_size + byte_index]
    }
  }
  output
}

///|
fn szip_deinterleave(
  data : FixedArray[Byte],
  word_size : Int32,
) -> FixedArray[Byte] raise Hdf5Error {
  guard word_size > 0 && data.length() % word_size == 0 else {
    raise InvalidField("SZIP wordsize does not divide the decoded input")
  }
  let words = data.length() / word_size
  let output = FixedArray::make(data.length(), b'\x00')
  for word in 0..<words {
    for byte_index in 0..<word_size {
      output[word * word_size + byte_index] = data[byte_index * words + word]
    }
  }
  output
}

///|
fn szip_add_padding(
  source : FixedArray[Byte],
  line_size : Int32,
  scanlines : Int32,
  padded_line_size : Int32,
  pixel_size : Int32,
  replicate_last_pixel : Bool,
) -> FixedArray[Byte] raise Hdf5Error {
  guard line_size > 0 &&
    scanlines >= 0 &&
    padded_line_size >= line_size &&
    pixel_size > 0 &&
    line_size % pixel_size == 0 &&
    padded_line_size % pixel_size == 0 else {
    raise InvalidField("invalid SZIP scanline geometry")
  }
  let output = FixedArray::make(padded_line_size * scanlines, b'\x00')
  let mut source_offset = 0
  for scanline in 0..<scanlines {
    let remaining = source.length() - source_offset
    let copied = if remaining < line_size { remaining } else { line_size }
    for index in 0..<copied {
      output[scanline * padded_line_size + index] = source[source_offset + index]
    }
    let padding = padded_line_size - copied
    if padding > 0 {
      let pixel_offset = if replicate_last_pixel && copied > 0 {
        source_offset + copied - pixel_size
      } else {
        -1
      }
      for offset in 0..<padding {
        if pixel_offset >= 0 {
          output[scanline * padded_line_size + copied + offset] = source[pixel_offset +
            offset % pixel_size]
        }
      }
    }
    source_offset = source_offset + copied
  }
  output
}

///|
fn szip_remove_padding(
  source : FixedArray[Byte],
  line_size : Int32,
  padded_line_size : Int32,
  expected_size : Int32,
) -> FixedArray[Byte] raise Hdf5Error {
  guard line_size > 0 &&
    padded_line_size >= line_size &&
    expected_size >= 0 &&
    expected_size <= source.length() else {
    raise InvalidField("invalid SZIP padded scanline geometry")
  }
  let output = FixedArray::make(expected_size, b'\x00')
  for index in 0..<expected_size {
    let scanline = index / line_size
    let within = index % line_size
    output[index] = source[scanline * padded_line_size + within]
  }
  output
}

///|
priv struct SzipBitReader {
  data : Bytes
  mut position : Int32
  mut accumulator : UInt64
  mut bits : Int32
}

///|
fn SzipBitReader::new(data : Bytes) -> SzipBitReader {
  { data, position: 0, accumulator: 0UL, bits: 0, }
}

///|
fn SzipBitReader::fill(
  self : SzipBitReader,
  count : Int32,
) -> Unit raise Hdf5Error {
  while self.bits < count {
    guard self.position < self.data.length() else {
      raise InvalidField("truncated SZIP entropy stream")
    }
    self.accumulator = (self.accumulator << 8) |
      self.data[self.position].to_uint64()
    self.position = self.position + 1
    self.bits = self.bits + 8
  }
}

///|
fn SzipBitReader::read(
  self : SzipBitReader,
  count : Int32,
) -> UInt32 raise Hdf5Error {
  guard count >= 0 && count <= 32 else {
    raise InvalidField("invalid SZIP bit count")
  }
  if count == 0 {
    return 0U
  }
  self.fill(count)
  self.bits = self.bits - count
  let mask = (1UL << count) - 1UL
  let value = ((self.accumulator >> self.bits) & mask).to_uint()
  self.accumulator = if self.bits == 0 {
    0UL
  } else {
    self.accumulator & ((1UL << self.bits) - 1UL)
  }
  value
}

///|
fn SzipBitReader::read_fs(self : SzipBitReader) -> UInt32 raise Hdf5Error {
  let mut length = 0U
  while self.read(1) == 0U {
    guard length < 0x7FFFFFFFU else {
      raise InvalidField("SZIP fundamental sequence is too long")
    }
    length = length + 1U
  }
  length
}

///|
priv struct SzipBitWriter {
  buffer : @buffer.Buffer
  mut accumulator : UInt64
  mut bits : Int32
}

///|
fn SzipBitWriter::new(size_hint : Int32) -> SzipBitWriter {
  { buffer: @buffer.Buffer::Buffer(size_hint~), accumulator: 0UL, bits: 0, }
}

///|
fn SzipBitWriter::write(
  self : SzipBitWriter,
  value : UInt32,
  count : Int32,
) -> Unit raise Hdf5Error {
  guard count >= 0 && count <= 32 else {
    raise InvalidField("invalid SZIP bit count")
  }
  if count == 0 {
    return
  }
  let mask = if count == 32 { 0xFFFFFFFFU } else { (1U << count) - 1U }
  self.accumulator = (self.accumulator << count) | (value & mask).to_uint64()
  self.bits = self.bits + count
  while self.bits >= 8 {
    self.bits = self.bits - 8
    self.buffer.write_byte(((self.accumulator >> self.bits) & 0xFFUL).to_byte())
  }
  self.accumulator = if self.bits == 0 {
    0UL
  } else {
    self.accumulator & ((1UL << self.bits) - 1UL)
  }
}

///|
fn SzipBitWriter::write_fs(
  self : SzipBitWriter,
  length : UInt32,
) -> Unit raise Hdf5Error {
  let mut remaining = length
  while remaining >= 32U {
    self.write(0U, 32)
    remaining = remaining - 32U
  }
  if remaining > 0U {
    self.write(0U, remaining.reinterpret_as_int())
  }
  self.write(1U, 1)
}

///|
fn SzipBitWriter::finish(self : SzipBitWriter) -> Bytes {
  if self.bits > 0 {
    self.buffer.write_byte(
      ((self.accumulator << (8 - self.bits)) & 0xFFUL).to_byte(),
    )
    self.accumulator = 0UL
    self.bits = 0
  }
  self.buffer.to_bytes()
}

///|
fn szip_preprocess(
  source : FixedArray[UInt32],
  output : FixedArray[UInt32],
  start : Int32,
  length : Int32,
  bits_per_pixel : Int32,
) -> Unit raise Hdf5Error {
  guard start >= 0 &&
    length > 0 &&
    start + length <= source.length() &&
    start + length <= output.length() else {
    raise InvalidField("invalid SZIP preprocessing range")
  }
  let maximum = szip_maximum_sample(bits_per_pixel)
  output[start] = 0U
  for index in 0..<(length - 1) {
    let previous = source[start + index]
    let current = source[start + index + 1]
    let difference = if current >= previous {
      let delta = current - previous
      if delta <= previous {
        2U * delta
      } else {
        current
      }
    } else {
      let delta = previous - current
      if delta <= maximum - previous {
        2U * delta - 1U
      } else {
        maximum - current
      }
    }
    output[start + index + 1] = difference
  }
}

///|
fn szip_unpreprocess(
  values : FixedArray[UInt32],
  start : Int32,
  length : Int32,
  bits_per_pixel : Int32,
) -> Unit raise Hdf5Error {
  guard start >= 0 && length > 0 && start + length <= values.length() else {
    raise InvalidField("invalid SZIP inverse preprocessing range")
  }
  let maximum = szip_maximum_sample(bits_per_pixel)
  let median = (maximum >> 1) + 1U
  let mut data = values[start] & maximum
  for index in 1..<length {
    let difference = values[start + index] & maximum
    let half = (difference >> 1) + (difference & 1U)
    let mask = if (data & median) != 0U { maximum } else { 0U }
    let next = if half <= (mask ^ data) {
      let delta = (difference >> 1) ^ (0xFFFFFFFFU ^ ((difference & 1U) - 1U))
      data + delta
    } else {
      mask ^ difference
    }
    data = next & maximum
    values[start + index] = data
  }
}

///|
fn szip_se_entry(index : Int32) -> (Int32, Int32) raise Hdf5Error {
  guard index >= 0 && index <= 90 else {
    raise InvalidField("invalid SZIP second-extension code")
  }
  let mut cursor = 0
  for row in 0..<13 {
    let base = cursor
    for _ in 0..<=row {
      if cursor == index {
        return (row, base)
      }
      cursor = cursor + 1
    }
  }
  raise InvalidField("invalid SZIP second-extension code")
}

///|
fn at_most(left : UInt32, right : UInt32) -> UInt32 {
  if left < right {
    left
  } else {
    right
  }
}

///|
fn decode_szip_entropy(
  data : Bytes,
  bits_per_pixel : Int32,
  block_size : Int32,
  rsi : Int32,
  preprocess : Bool,
  total_samples : Int32,
) -> FixedArray[UInt32] raise Hdf5Error {
  guard bits_per_pixel > 0 &&
    bits_per_pixel <= 32 &&
    block_size > 0 &&
    rsi > 0 &&
    total_samples >= 0 &&
    total_samples % block_size == 0 &&
    total_samples / block_size % rsi == 0 else {
    raise InvalidField("invalid SZIP entropy geometry")
  }
  let id_length = szip_identifier_length(bits_per_pixel)
  let uncompressed_id = (1U << id_length) - 1U
  let values = FixedArray::make(total_samples, 0U)
  let reader = SzipBitReader::new(data)
  let mut block = 0
  let block_count = total_samples / block_size
  while block < block_count {
    let rsi_start = block * block_size
    let rsi_blocks = if block_count - block < rsi {
      block_count - block
    } else {
      rsi
    }
    let mut within_rsi = 0
    while within_rsi < rsi_blocks {
      let reference = preprocess && within_rsi == 0
      let block_start = rsi_start + within_rsi * block_size
      let identifier = reader.read(id_length)
      if identifier == 0U {
        let second_extension = reader.read(1)
        if second_extension == 0U {
          let reference_value = if reference {
            reader.read(bits_per_pixel)
          } else {
            0U
          }
          let encoded_blocks = reader.read_fs()
          let mut zero_blocks = encoded_blocks + 1U
          if zero_blocks == 5U {
            zero_blocks = at_most(
              (rsi_blocks - within_rsi).reinterpret_as_uint(),
              64U - within_rsi.reinterpret_as_uint() % 64U,
            )
          } else if zero_blocks > 5U {
            zero_blocks = zero_blocks - 1U
          }
          guard zero_blocks > 0U &&
            zero_blocks <= (rsi_blocks - within_rsi).reinterpret_as_uint() else {
            raise InvalidField(
              "SZIP zero block run exceeds its reference interval",
            )
          }
          let run = zero_blocks.reinterpret_as_int()
          if reference {
            values[block_start] = reference_value
          }
          block = block + run
          within_rsi = within_rsi + run
        } else {
          let mut produced = 0
          if reference {
            values[block_start] = reader.read(bits_per_pixel)
            produced = 1
          }
          while produced < block_size {
            let code = reader.read_fs().reinterpret_as_int()
            let (first, base) = szip_se_entry(code)
            let delta = code - base
            if produced < block_size {
              values[block_start + produced] = (first - delta).reinterpret_as_uint() &
                szip_maximum_sample(bits_per_pixel)
              produced = produced + 1
            }
            if produced < block_size {
              values[block_start + produced] = delta.reinterpret_as_uint() &
                szip_maximum_sample(bits_per_pixel)
              produced = produced + 1
            }
          }
          block = block + 1
          within_rsi = within_rsi + 1
        }
      } else if identifier == uncompressed_id {
        for index in 0..<block_size {
          values[block_start + index] = reader.read(bits_per_pixel)
        }
        block = block + 1
        within_rsi = within_rsi + 1
      } else {
        let split_bits = identifier.reinterpret_as_int() - 1
        let mut offset = 0
        if reference {
          values[block_start] = reader.read(bits_per_pixel)
          offset = 1
        }
        let encoded_count = block_size - offset
        for index in 0..<encoded_count {
          values[block_start + offset + index] = reader.read_fs() << split_bits
        }
        if split_bits > 0 {
          for index in 0..<encoded_count {
            values[block_start + offset + index] = values[block_start +
              offset +
              index] |
              reader.read(split_bits)
          }
        }
        block = block + 1
        within_rsi = within_rsi + 1
      }
    }
    if preprocess {
      szip_unpreprocess(
        values,
        rsi_start,
        rsi_blocks * block_size,
        bits_per_pixel,
      )
    }
  }
  values
}

///|
fn decode_szip_chunk(
  data : Bytes,
  parameters : Array[UInt32],
  expected_size : Int32,
) -> Bytes raise Hdf5Error {
  let parsed = parse_szip_parameters(parameters)
  guard data.length() >= 4 else { raise InvalidField("truncated SZIP chunk") }
  let stored_size = Reader::at(data, 0).read_u32_le()
  guard stored_size == expected_size.reinterpret_as_uint() else {
    raise InvalidField("SZIP chunk declares a different decoded size")
  }
  let bits_per_pixel = parsed.bits_per_pixel
  let interleaved = bits_per_pixel == 32 || bits_per_pixel == 64
  let entropy_bits = if interleaved { 8 } else { bits_per_pixel }
  let pixel_size = szip_sample_width(entropy_bits)
  guard expected_size >= 0 && expected_size % pixel_size == 0 else {
    raise InvalidField("SZIP chunk size is not aligned to its samples")
  }
  let scanlines = (expected_size / pixel_size + parsed.pixels_per_scanline - 1) /
    parsed.pixels_per_scanline
  let rsi = (parsed.pixels_per_scanline + parsed.pixels_per_block - 1) /
    parsed.pixels_per_block
  let padded_line = rsi * parsed.pixels_per_block * pixel_size
  guard padded_line > 0 &&
    scanlines >= 0 &&
    scanlines <= 0x7FFFFFFF / padded_line else {
    raise InvalidField("SZIP padded chunk is too large")
  }
  let padded_size = padded_line * scanlines
  let samples = decode_szip_entropy(
    data.get_view(start=4, end=data.length()).unwrap().to_owned(),
    entropy_bits,
    parsed.pixels_per_block,
    rsi,
    szip_uses_preprocessing(parsed),
    padded_size / pixel_size,
  )
  let decoded = szip_samples_to_bytes(
    samples,
    entropy_bits,
    !szip_uses_msb_order(parsed),
  )
  let unpadded = if parsed.pixels_per_scanline % parsed.pixels_per_block == 0 {
    decoded
  } else {
    szip_remove_padding(
      decoded,
      parsed.pixels_per_scanline * pixel_size,
      padded_line,
      expected_size,
    )
  }
  if interleaved {
    let result = szip_deinterleave(unpadded, bits_per_pixel / 8)
    guard result.length() == expected_size else {
      raise InvalidField("SZIP decoded size does not match the chunk")
    }
    result.unsafe_reinterpret_as_bytes()
  } else if unpadded.length() == expected_size {
    unpadded.unsafe_reinterpret_as_bytes()
  } else {
    let result = FixedArray::make(expected_size, b'\x00')
    for index in 0..<expected_size {
      result[index] = unpadded[index]
    }
    result.unsafe_reinterpret_as_bytes()
  }
}

///|
fn szip_split_length(
  values : FixedArray[UInt32],
  start : Int32,
  count : Int32,
  split_bits : Int32,
) -> Int64 {
  let mut length = 0L
  for index in 0..<count {
    length = length + (values[start + index] >> split_bits).to_int64() + 1L
  }
  length + (split_bits * count).to_int64()
}

///|
fn encode_szip_entropy(
  samples : FixedArray[UInt32],
  bits_per_pixel : Int32,
  block_size : Int32,
  rsi : Int32,
  preprocess : Bool,
) -> Bytes raise Hdf5Error {
  guard bits_per_pixel > 0 &&
    bits_per_pixel <= 32 &&
    block_size > 0 &&
    rsi > 0 &&
    samples.length() % block_size == 0 &&
    samples.length() / block_size % rsi == 0 else {
    raise InvalidField("invalid SZIP entropy geometry")
  }
  let id_length = szip_identifier_length(bits_per_pixel)
  let uncompressed_id = (1U << id_length) - 1U
  let maximum_split = (1 << id_length) - 3
  let transformed = FixedArray::make(samples.length(), 0U)
  let writer = SzipBitWriter::new(samples.length())
  let block_count = samples.length() / block_size
  let mut rsi_start_block = 0
  while rsi_start_block < block_count {
    let rsi_start = rsi_start_block * block_size
    let rsi_blocks = if block_count - rsi_start_block < rsi {
      block_count - rsi_start_block
    } else {
      rsi
    }
    let rsi_samples = rsi_blocks * block_size
    if preprocess {
      szip_preprocess(
        samples, transformed, rsi_start, rsi_samples, bits_per_pixel,
      )
    } else {
      for index in 0..<rsi_samples {
        transformed[rsi_start + index] = samples[rsi_start + index]
      }
    }
    for block_index in 0..<rsi_blocks {
      let reference = preprocess && block_index == 0
      let start = rsi_start + block_index * block_size
      let encoded_start = start + (if reference { 1 } else { 0 })
      let encoded_count = block_size - (if reference { 1 } else { 0 })
      let mut zero = true
      for index in 0..<block_size {
        if transformed[start + index] != 0U {
          zero = false
          break
        }
      }
      if zero {
        writer.write(0U, id_length)
        writer.write(0U, 1)
        if reference {
          writer.write(samples[start], bits_per_pixel)
        }
        writer.write_fs(0U)
        continue
      }
      let mut best_split = 0
      let mut best_length = -1L
      for split_bits in 0..<=maximum_split {
        let length = (id_length + (if reference { bits_per_pixel } else { 0 })).to_int64() +
          szip_split_length(
            transformed, encoded_start, encoded_count, split_bits,
          )
        if best_length < 0L || length < best_length {
          best_length = length
          best_split = split_bits
        }
      }
      let uncompressed_length = (id_length + bits_per_pixel * block_size).to_int64()
      if best_length <= uncompressed_length {
        writer.write((best_split + 1).reinterpret_as_uint(), id_length)
        if reference {
          writer.write(samples[start], bits_per_pixel)
        }
        for index in 0..<encoded_count {
          writer.write_fs(transformed[encoded_start + index] >> best_split)
        }
        if best_split > 0 {
          for index in 0..<encoded_count {
            writer.write(
              transformed[encoded_start + index] & ((1U << best_split) - 1U),
              best_split,
            )
          }
        }
      } else {
        writer.write(uncompressed_id, id_length)
        if reference {
          writer.write(samples[start], bits_per_pixel)
        }
        for index in 0..<encoded_count {
          writer.write(transformed[encoded_start + index], bits_per_pixel)
        }
      }
    }
    rsi_start_block = rsi_start_block + rsi_blocks
  }
  writer.finish()
}

///|
fn encode_szip_chunk(
  data : Bytes,
  parameters : Array[UInt32],
) -> Bytes raise Hdf5Error {
  let parsed = parse_szip_parameters(parameters)
  let bits_per_pixel = parsed.bits_per_pixel
  let interleaved = bits_per_pixel == 32 || bits_per_pixel == 64
  let entropy_bits = if interleaved { 8 } else { bits_per_pixel }
  let pixel_size = szip_sample_width(entropy_bits)
  let source = if interleaved {
    szip_interleave(data, bits_per_pixel / 8)
  } else {
    let bytes = FixedArray::make(data.length(), b'\x00')
    for index in 0..<data.length() {
      bytes[index] = data[index]
    }
    bytes
  }
  guard source.length() % pixel_size == 0 else {
    raise InvalidField("SZIP input size is not aligned to its samples")
  }
  let sample_count = source.length() / pixel_size
  let rsi = (parsed.pixels_per_scanline + parsed.pixels_per_block - 1) /
    parsed.pixels_per_block
  let scanlines = (sample_count + parsed.pixels_per_scanline - 1) /
    parsed.pixels_per_scanline
  let padded_line = rsi * parsed.pixels_per_block * pixel_size
  guard padded_line > 0 &&
    scanlines >= 0 &&
    scanlines <= 0x7FFFFFFF / padded_line else {
    raise InvalidField("SZIP padded chunk is too large")
  }
  let padded = szip_add_padding(
    source,
    parsed.pixels_per_scanline * pixel_size,
    scanlines,
    padded_line,
    pixel_size,
    szip_uses_preprocessing(parsed),
  )
  let samples = szip_bytes_to_samples(
    padded.unsafe_reinterpret_as_bytes(),
    entropy_bits,
    !szip_uses_msb_order(parsed),
  )
  let entropy = encode_szip_entropy(
    samples,
    entropy_bits,
    parsed.pixels_per_block,
    rsi,
    szip_uses_preprocessing(parsed),
  )
  let output = @buffer.Buffer::Buffer(size_hint=entropy.length() + 4)
  output.write_uint_le(data.length().reinterpret_as_uint())
  output.write_bytes(entropy)
  output.to_bytes()
}
