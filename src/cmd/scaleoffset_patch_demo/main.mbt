///|
fn scaleoffset_patch_full(file : @lib.Hdf5File) -> Bytes raise @lib.Hdf5Error {
  let int32_full : Array[Int32] = [
    -2147483648, 2147483647, -2147483648, 2147483647,
  ]
  let int16_full : Array[Int32] = [-32768, 32767, -32768, 32767]
  let float32_full : Array[Float] = [
    Float(-1.0e10),
    Float(1.0e10),
    Float(-1.0e10),
    Float(1.0e10),
  ]
  let float64_full : Array[Double] = [-1.0e20, 1.0e20, -1.0e20, 1.0e20]
  let bytes = file.patch_dataset_values(
    "/int32_auto_full",
    @lib.Int32Values(int32_full),
  )
  let bytes = @lib.Hdf5File::parse(bytes).patch_dataset_values(
    "/int16_be_auto_full",
    @lib.Int16Values(int16_full),
  )
  let bytes = @lib.Hdf5File::parse(bytes).patch_dataset_values(
    "/float32_auto_full",
    @lib.Float32Values(float32_full),
  )
  let bytes = @lib.Hdf5File::parse(bytes).patch_dataset_values(
    "/float32_be_auto_full",
    @lib.Float32Values(float32_full),
  )
  let bytes = @lib.Hdf5File::parse(bytes).patch_dataset_values(
    "/float64_auto_full",
    @lib.Float64Values(float64_full),
  )
  @lib.Hdf5File::parse(bytes).patch_dataset_values(
    "/float32_pipeline_full",
    @lib.Float32Values(float32_full),
  )
}

///|
fn scaleoffset_patch_narrow(file : @lib.Hdf5File) -> Bytes raise @lib.Hdf5Error {
  let int32_narrow : Array[Int32] = [10, 20, 30, 40]
  let int16_narrow : Array[Int32] = [100, 200, 300, 400]
  let float32_narrow : Array[Float] = [
    Float(1.0),
    Float(2.0),
    Float(3.0),
    Float(4.0),
  ]
  let float64_narrow : Array[Double] = [1.0, 2.0, 3.0, 4.0]
  let bytes = file.patch_dataset_values(
    "/int32_auto_full",
    @lib.Int32Values(int32_narrow),
  )
  let bytes = @lib.Hdf5File::parse(bytes).patch_dataset_values(
    "/int16_be_auto_full",
    @lib.Int16Values(int16_narrow),
  )
  let bytes = @lib.Hdf5File::parse(bytes).patch_dataset_values(
    "/float32_auto_full",
    @lib.Float32Values(float32_narrow),
  )
  let bytes = @lib.Hdf5File::parse(bytes).patch_dataset_values(
    "/float32_be_auto_full",
    @lib.Float32Values(float32_narrow),
  )
  let bytes = @lib.Hdf5File::parse(bytes).patch_dataset_values(
    "/float64_auto_full",
    @lib.Float64Values(float64_narrow),
  )
  @lib.Hdf5File::parse(bytes).patch_dataset_values(
    "/float32_pipeline_full",
    @lib.Float32Values(float32_narrow),
  )
}

///|
fn run(args : Array[String]) -> Int32 {
  if args.length() != 7 {
    eprintln(
      "usage: moon run src/cmd/scaleoffset_patch_demo -- " +
      "<full-fixture> <v1-fixture> <full-output> <narrow-output> " +
      "<v1-full-output> <v1-narrow-output>",
    )
    return 2
  }
  try {
    let full_bytes = @fs.read_file_to_bytes(args[1])
    let full_output = scaleoffset_patch_full(@lib.Hdf5File::parse(full_bytes))
    @fs.write_bytes_to_file(args[3], full_output)
    let narrow_output = scaleoffset_patch_narrow(
      @lib.Hdf5File::parse(full_output),
    )
    @fs.write_bytes_to_file(args[4], narrow_output)
    let v1_bytes = @fs.read_file_to_bytes(args[2])
    let v1_full_output = @lib.Hdf5File::parse(v1_bytes).patch_dataset_values(
      "/v1",
      @lib.Int32Values([-2147483648, 2147483647, -2147483648, 2147483647]),
    )
    let v1_full_output = @lib.Hdf5File::parse(v1_full_output).patch_dataset_values(
      "/v1_sparse",
      @lib.Int32Values([-2147483648, 2147483647, -2147483648, 2147483647]),
    )
    @fs.write_bytes_to_file(args[5], v1_full_output)
    let v1_narrow_output = @lib.Hdf5File::parse(v1_full_output).patch_dataset_values(
      "/v1",
      @lib.Int32Values([10, 20, 30, 40]),
    )
    let v1_narrow_output = @lib.Hdf5File::parse(v1_narrow_output).patch_dataset_values(
      "/v1_sparse",
      @lib.Int32Values([10, 20, 30, 40]),
    )
    @fs.write_bytes_to_file(args[6], v1_narrow_output)
    println("wrote scale-offset patch outputs")
    0
  } catch {
    error => {
      eprintln("scale-offset patch error: " + error.to_string())
      1
    }
  }
}

///|
fn main {
  @sys.exit(run(@env.args()))
}
