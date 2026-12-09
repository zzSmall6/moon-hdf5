///|
fn run(args : Array[String]) -> Int32 {
  try {
    let writer = @lib.Hdf5Writer::new()
    let u8 : Array[UInt32] = Array::makei(55, index => {
      ((index * 13) & 255).reinterpret_as_uint()
    })
    let i16 : Array[Int32] = Array::makei(78, index => index * 17 % 200 - 100)
    let i32 : Array[Int32] = Array::makei(68, index => index * 19 % 300 - 150)
    let i64 : Array[Int64] = Array::makei(80, index => {
      (index * 23 % 500 - 250).to_int64()
    })
    writer.add_chunked_dataset("/u8", [5UL, 11UL], [3U, 8U], UInt8Values(u8), filters=[
      Szip(NearestNeighbor, 8),
    ])
    writer.add_chunked_dataset(
      "/i16",
      [6UL, 13UL],
      [3U, 8U],
      Int16Values(i16),
      filters=[Shuffle, Szip(EntropyCoding, 8), Fletcher32],
    )
    writer.add_chunked_dataset(
      "/i32",
      [4UL, 17UL],
      [3U, 9U],
      Int32Values(i32),
      filters=[Szip(NearestNeighbor, 4)],
    )
    writer.add_chunked_dataset(
      "/i64",
      [4UL, 20UL],
      [2U, 5U],
      Int64Values(i64),
      filters=[Szip(EntropyCoding, 8), Fletcher32],
    )
    @fs.write_bytes_to_file(args[1], writer.encode())
    println("wrote " + args[1])
    0
  } catch {
    error => {
      eprintln("SZIP write error: " + error.to_string())
      1
    }
  }
}

///|
fn main {
  let args = @env.args()
  if args.length() != 2 {
    eprintln("usage: moon run src/cmd/szip_demo -- <output.h5>")
    @sys.exit(2)
  }
  @sys.exit(run(args))
}
