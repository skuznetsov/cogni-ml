require "spec"
require "digest/sha256"
require "./gdp_v_trial"

private def gdp_v_document(payload_sha256 : String, *, schema : String = "dory2-gdp-v-q4k-ac",
                           version : Int32 = 1, shape : Array(Int32) = [3072, 9216],
                           visits : Array(Array(Int32)) = [[0, 0]], visit_count : Int32 = 1,
                           source_bytes : Int64 = 23_224_320_i64,
                           payload_bytes : Int64 = 15_925_248_i64,
                           payload_file : String = "0.q4") : String
  JSON.build do |json|
    json.object do
      json.field "schema", schema
      json.field "version", version
      json.field "loops", 2
      json.field "cache_mode", "per_loop"
      json.field "visits" do
        json.array do
          visits.each do |pair|
            json.array { pair.each { |value| json.number(value) } }
          end
        end
      end
      json.field "tensors" do
        json.array do
          json.object do
            json.field "physical_id", 0
            json.field "name", "blk.0.attn_v.weight"
            json.field "shape", shape
            json.field "visit_count", visit_count
            json.field "source" do
              json.object do
                json.field "type", "Q6_K"
                json.field "nbytes", source_bytes
                json.field "sha256", "a" * 64
              end
            end
            json.field "payload" do
              json.object do
                json.field "file", payload_file
                json.field "type", "Q4_K"
                json.field "nbytes", payload_bytes
                json.field "sha256", payload_sha256
              end
            end
          end
        end
      end
    end
  end
end

private def gdp_v_temp_dir : String
  path = File.join(Dir.tempdir, "dory2-gdp-v-#{Process.pid}-#{Random.rand(1_000_000_000)}")
  Dir.mkdir(path)
  path
end

private def gdp_v_write_payload(path : String, bytes : Bytes) : Nil
  File.open(path, "wb") { |file| file.write(bytes) }
end

private def gdp_v_remove_dir(path : String) : Nil
  Dir.glob(File.join(path, "*")).each { |entry| File.delete(entry) }
  Dir.delete(path)
end

describe Dory2Reference::GDPVTrial::Manifest do
  it "loads a v1 manifest and verifies a checksummed Q4_K payload" do
    dir = gdp_v_temp_dir
    begin
      payload = Bytes.new(Dory2Reference::GDPVTrial::Q4_MATRIX_BYTES.to_i, 0_u8)
      gdp_v_write_payload(File.join(dir, "0.q4"), payload)
      File.write(File.join(dir, "manifest.json"), gdp_v_document(Digest::SHA256.hexdigest(payload)))

      manifest = Dory2Reference::GDPVTrial::Manifest.new(dir)
      manifest.tensors.size.should eq(1)
      manifest.visits.should eq([{0, 0}])
      manifest.verify_payload_files!
    ensure
      gdp_v_remove_dir(dir)
    end
  end

  it "rejects a payload whose bytes changed after the manifest was written" do
    dir = gdp_v_temp_dir
    begin
      payload = Bytes.new(Dory2Reference::GDPVTrial::Q4_MATRIX_BYTES.to_i, 0_u8)
      path = File.join(dir, "0.q4")
      gdp_v_write_payload(path, payload)
      File.write(File.join(dir, "manifest.json"), gdp_v_document(Digest::SHA256.hexdigest(payload)))
      manifest = Dory2Reference::GDPVTrial::Manifest.new(dir)

      File.open(path, "r+") do |file|
        file.seek(Dory2Reference::GDPVTrial::Q4_MATRIX_BYTES - 1)
        file.write_byte(1_u8)
      end
      expect_raises(ArgumentError) { manifest.verify_payload_files! }
    ensure
      gdp_v_remove_dir(dir)
    end
  end

  it "rejects schema, version, shape, byte count, and selection path drift" do
    dir = gdp_v_temp_dir
    begin
      path = File.join(dir, "manifest.json")
      digest = "b" * 64
      [
        gdp_v_document(digest, schema: "other"),
        gdp_v_document(digest, version: 2),
        gdp_v_document(digest, shape: [9216, 3072]),
        gdp_v_document(digest, source_bytes: 1_i64),
        gdp_v_document(digest, payload_bytes: 1_i64),
        gdp_v_document(digest, payload_file: "../outside.q4"),
        gdp_v_document(digest, visits: [[-1, 0]]),
      ].each do |document|
        File.write(path, document)
        expect_raises(Exception) { Dory2Reference::GDPVTrial::Manifest.new(dir) }
      end
    ensure
      gdp_v_remove_dir(dir)
    end
  end

  it "rejects a symlinked payload file" do
    dir = gdp_v_temp_dir
    outside = File.join(Dir.tempdir, "dory2-gdp-v-outside-#{Process.pid}-#{Random.rand(1_000_000_000)}")
    begin
      File.write(outside, "outside")
      File.symlink(outside, File.join(dir, "0.q4"))
      File.write(File.join(dir, "manifest.json"), gdp_v_document("c" * 64))
      manifest = Dory2Reference::GDPVTrial::Manifest.new(dir)
      expect_raises(ArgumentError) { manifest.verify_payload_files! }
    ensure
      File.delete(File.join(dir, "0.q4")) if File.symlink?(File.join(dir, "0.q4"))
      File.delete(outside) if File.exists?(outside)
      gdp_v_remove_dir(dir)
    end
  end

  it "rejects nonfinite Q6_K source and Q4_K payload scale metadata" do
    q6 = Bytes.new(Dory2Reference::GDPVTrial::Q6_BLOCK_BYTES, 0_u8)
    Dory2Reference::GDPVTrial::Manifest.validate_q6_metadata!(q6)
    q6[209] = 0x7c_u8
    expect_raises(ArgumentError) { Dory2Reference::GDPVTrial::Manifest.validate_q6_metadata!(q6) }

    q4 = Bytes.new(Dory2Reference::GDPVTrial::Q4_BLOCK_BYTES, 0_u8)
    Dory2Reference::GDPVTrial::Manifest.validate_q4_metadata!(q4)
    q4[3] = 0xfc_u8
    expect_raises(ArgumentError) { Dory2Reference::GDPVTrial::Manifest.validate_q4_metadata!(q4) }
  end

  it "detects source and payload digest tampering" do
    bytes = "source tensor".to_slice
    digest = Digest::SHA256.hexdigest(bytes)
    Dory2Reference::GDPVTrial::Manifest.verify_sha256!(bytes, digest, "fixture")
    expect_raises(ArgumentError) do
      Dory2Reference::GDPVTrial::Manifest.verify_sha256!("changed tensor".to_slice, digest, "fixture")
    end
  end
end
