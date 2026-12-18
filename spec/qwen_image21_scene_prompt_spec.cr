require "spec"
require "../src/ml/models/qwen_image21/scene_prompt"

private alias Scene = ML::QwenImage21::ScenePrompt

describe Scene do
  it "uses a single plain description for Qwen and preserves literal lettering" do
    result = Scene.expand("qwen-image21", "sign «НОЧЬ»", 768, 512) do |_, input, _|
      JSON.parse(input)["aspect_ratio"].as_s.should eq("3:2")
      "A sign reading \"НОЧЬ\"."
    end
    result.should eq("A sign reading \"НОЧЬ\".")
    expect_raises(ArgumentError, /lettering/) do
      Scene.expand("qwen-image21", "sign \"NOON\"", 512, 512) { "Midnight." }
    end
    expect_raises(ArgumentError) do
      Scene.expand("qwen-image21", "street", 512, 512) { "<think>hidden</think>street" }
    end
  end

  it "does not treat a longer word as the requested lettering" do
    expect_raises(ArgumentError, /lettering/) do
      Scene.expand("qwen-image21", "sign «Маяк»", 512, 512) { "A sign reading Маяковский." }
    end
    expect_raises(ArgumentError, /lettering/) do
      Scene.expand("ideogram46", "sign «Маяк»", 512, 512) do |_, input, _|
        if JSON.parse(input)["brief"]?
          %({"compositional_deconstruction":{"background":"wall","elements":[{"type":"text","text":"Маяк 2","desc":"sign"}]}})
        else
          "A sign reading Маяк."
        end
      end
    end
  end

  it "formats an Ideogram caption from the brief and the original request" do
    calls = 0
    caption = Scene.expand("ideogram46", "sign «НОЧЬ»", 512, 512) do |_, input, _|
      calls += 1
      if calls == 1
        "A sign reading НОЧЬ."
      else
        JSON.parse(input)["brief"].as_s.should eq("A sign reading НОЧЬ.")
        JSON.parse(input)["prompt"].as_s.should eq("sign «НОЧЬ»")
        %({"compositional_deconstruction":{"elements":[{"desc":"red lettering","text":"НОЧЬ","type":"text","bbox":[0,50,80,200]}],"background":"wall"},"high_level_description":"sign"})
      end
    end
    calls.should eq(2)
    caption.should eq(%({"high_level_description":"A sign reading НОЧЬ.","compositional_deconstruction":{"background":"wall","elements":[{"type":"text","bbox":[0,50,80,200],"text":"НОЧЬ","desc":"red lettering"}]}}))
  end

  it "accepts a single fenced JSON object without accepting surrounding commentary" do
    object = %({"compositional_deconstruction":{"background":"yellow wall","elements":[]}})
    fenced = "```json\n#{object}\n```"
    result = Scene.expand("ideogram46", "wall", 512, 512) { |_, input, _| JSON.parse(input)["brief"]? ? fenced : "Wall." }
    JSON.parse(result)["compositional_deconstruction"]["background"].as_s.should eq("yellow wall")
    expect_raises(ArgumentError) do
      Scene.expand("ideogram46", "wall", 512, 512) { |_, input, _| JSON.parse(input)["brief"]? ? "Intro\n#{fenced}" : "Wall." }
    end
  end

  it "rejects empty, broken, or impossible Ideogram layouts" do
    ["{}", "not a caption", %({"compositional_deconstruction":{"background":"\\u0000","elements":[]}}),
     %({"compositional_deconstruction":{"background":"wall","elements":[{"type":"obj","bbox":[500,50,200,900],"desc":"sign"}]}})].each do |bad|
      expect_raises(ArgumentError) do
        Scene.expand("ideogram46", "sign", 512, 512) { |_, input, _| JSON.parse(input)["brief"]? ? bad : "A sign." }
      end
    end
  end
end
