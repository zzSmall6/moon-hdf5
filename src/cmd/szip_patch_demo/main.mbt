///|
fn run(args : Array[String]) -> Int32 {
  if args.length() != 3 {
    eprintln(
      "usage: moon run src/cmd/szip_patch_demo -- <input.h5> <output.h5>",
    )
    return 2
  }
  try {
    let file = @lib.Hdf5File::parse(@fs.read_file_to_bytes(args[1]))
    let replacement : Array[Int32] = Array::makei(36, index => 1000 + index)
    let patched = @lib.Hdf5File::parse(
      file.patch_dataset_values("/shuffle_szip", @lib.Int32Values(replacement)),
    )
    let patched64 : Array[Int64] = Array::makei(20, index => {
      5000L + index.to_int64()
    })
    let patched = @lib.Hdf5File::parse(
      patched.patch_dataset_values("/i64_nn", @lib.Int64Values(patched64)),
    )
    let resized = patched.resize_dataset("/shuffle_szip", [3UL, 9UL])
    @fs.write_bytes_to_file(args[2], resized)
    println("wrote " + args[2])
    0
  } catch {
    error => {
      eprintln("SZIP patch error: " + error.to_string())
      1
    }
  }
}

///|
fn main {
  @sys.exit(run(@env.args()))
}
