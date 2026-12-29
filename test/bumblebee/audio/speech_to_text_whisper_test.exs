defmodule Bumblebee.Audio.SpeechToTextWhisperTest do
  use ExUnit.Case, async: false

  import Bumblebee.TestHelpers

  @moduletag serving_test_tags()

  @audio_dir Path.expand("../../fixtures/audio", __DIR__)

  setup_all do
    {:ok, model_info} = Bumblebee.load_model({:hf, "openai/whisper-tiny"})
    {:ok, featurizer} = Bumblebee.load_featurizer({:hf, "openai/whisper-tiny"})
    {:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "openai/whisper-tiny"})
    {:ok, generation_config} = Bumblebee.load_generation_config({:hf, "openai/whisper-tiny"})

    %{
      model_info: model_info,
      featurizer: featurizer,
      tokenizer: tokenizer,
      generation_config: generation_config
    }
  end

  test "generates transcription", ctx do
    %{
      model_info: model_info,
      featurizer: featurizer,
      tokenizer: tokenizer,
      generation_config: generation_config
    } = ctx

    serving =
      Bumblebee.Audio.speech_to_text_whisper(
        model_info,
        featurizer,
        tokenizer,
        generation_config,
        defn_options: [compiler: EXLA]
      )

    audio =
      Path.join(
        @audio_dir,
        "common_voice/a6c7706a220eeea7ee3687c1122fe7ac17962d2449d25b6db37cc41cdaace442683e11945b6f581e73941c3083cd4eecfafc938840459cd8c571dae7774ee687_pcm_f32le_16000.bin"
      )
      |> File.read!()
      |> Nx.from_binary(:f32)

    assert drop_avg_log_prob(Nx.Serving.run(serving, audio)) == %{
             chunks: [
               %{
                 text: " Tower of strength.",
                 start_timestamp_seconds: nil,
                 end_timestamp_seconds: nil
               }
             ]
           }
  end

  test "returns average log probability of the tokens in each chunk", ctx do
    %{
      model_info: model_info,
      featurizer: featurizer,
      tokenizer: tokenizer,
      generation_config: generation_config
    } = ctx

    serving =
      Bumblebee.Audio.speech_to_text_whisper(
        model_info,
        featurizer,
        tokenizer,
        generation_config,
        language: "en",
        defn_options: [compiler: EXLA]
      )

    audio =
      Path.join(
        @audio_dir,
        "common_voice/a6c7706a220eeea7ee3687c1122fe7ac17962d2449d25b6db37cc41cdaace442683e11945b6f581e73941c3083cd4eecfafc938840459cd8c571dae7774ee687_pcm_f32le_16000.bin"
      )
      |> File.read!()
      |> Nx.from_binary(:f32)

    # Compute the expected value with a separate pass of the model over
    # the whole sequence

    %{language_to_token_id: %{"en" => language_id}, task_to_token_id: %{transcribe: task_id}} =
      generation_config.extra_config

    prefix = [
      generation_config.decoder_start_token_id,
      language_id,
      task_id,
      generation_config.extra_config.no_timestamps_token_id
    ]

    tokenizer = Bumblebee.configure(tokenizer, add_special_tokens: false)

    text_ids =
      Bumblebee.apply_tokenizer(tokenizer, " Tower of strength.")["input_ids"]
      |> Nx.to_flat_list()

    inputs =
      featurizer
      |> Bumblebee.apply_featurizer(audio)
      |> Map.put("decoder_input_ids", Nx.tensor([prefix ++ text_ids]))

    logits = Axon.predict(model_info.model, model_info.params, inputs, compiler: EXLA).logits[0]

    # Suppressed tokens are never generated
    suppressed? =
      Nx.iota({1, Nx.axis_size(logits, -1), 1})
      |> Nx.equal(Nx.tensor(generation_config.suppressed_token_ids))
      |> Nx.any(axes: [-1])
      |> Nx.broadcast(logits)

    logits = Nx.select(suppressed?, Nx.Constants.neg_infinity(), logits)

    log_probs = Axon.Activations.log_softmax(logits, axis: -1)

    expected =
      text_ids
      |> Enum.with_index(length(prefix) - 1)
      |> Enum.map(fn {token_id, idx} -> Nx.to_number(log_probs[idx][token_id]) end)
      |> then(&(Enum.sum(&1) / length(&1)))

    assert %{chunks: [%{text: " Tower of strength.", avg_log_prob: avg_log_prob}]} =
             Nx.Serving.run(serving, audio)

    assert_in_delta avg_log_prob, expected, 1.0e-3
  end

  test "supports compilation", ctx do
    %{
      model_info: model_info,
      featurizer: featurizer,
      tokenizer: tokenizer,
      generation_config: generation_config
    } = ctx

    serving =
      Bumblebee.Audio.speech_to_text_whisper(
        model_info,
        featurizer,
        tokenizer,
        generation_config,
        defn_options: [compiler: EXLA]
      )

    audio =
      Path.join(
        @audio_dir,
        "common_voice/a6c7706a220eeea7ee3687c1122fe7ac17962d2449d25b6db37cc41cdaace442683e11945b6f581e73941c3083cd4eecfafc938840459cd8c571dae7774ee687_pcm_f32le_16000.bin"
      )
      |> File.read!()
      |> Nx.from_binary(:f32)

    assert drop_avg_log_prob(Nx.Serving.run(serving, audio)) == %{
             chunks: [
               %{
                 text: " Tower of strength.",
                 start_timestamp_seconds: nil,
                 end_timestamp_seconds: nil
               }
             ]
           }
  end

  test "long-form transcription with chunking", ctx do
    %{
      model_info: model_info,
      featurizer: featurizer,
      tokenizer: tokenizer,
      generation_config: generation_config
    } = ctx

    serving =
      Bumblebee.Audio.speech_to_text_whisper(
        model_info,
        featurizer,
        tokenizer,
        generation_config,
        chunk_num_seconds: 30,
        defn_options: [compiler: EXLA],
        compile: [batch_size: 4]
      )

    audio =
      Path.join(@audio_dir, "librivox/46s_pcm_f32le_16000.bin")
      |> File.read!()
      |> Nx.from_binary(:f32)

    assert drop_avg_log_prob(Nx.Serving.run(serving, audio)) == %{
             chunks: [
               %{
                 text:
                   " An awakening from the book of Irish poetry part 1, read for LibriVox.org by Sonja. An awakening by Alice Pirlong. O spring will wake in the heart of me with the rapture of blown violets, when the green bud quickens on every tree to spring will wake in the heart of me, and queues of honey",
                 start_timestamp_seconds: nil,
                 end_timestamp_seconds: nil
               },
               %{
                 text:
                   " will reign on the lee, tangling the grasses in silver nets. Yes, spring will awaken the heart of me with the rapture of blown violets. End of an awakening, this recording is in the public domain.",
                 start_timestamp_seconds: nil,
                 end_timestamp_seconds: nil
               }
             ]
           }
  end

  test "long-form transcription with enumerable input", ctx do
    %{
      model_info: model_info,
      featurizer: featurizer,
      tokenizer: tokenizer,
      generation_config: generation_config
    } = ctx

    serving =
      Bumblebee.Audio.speech_to_text_whisper(
        model_info,
        featurizer,
        tokenizer,
        generation_config,
        chunk_num_seconds: 30,
        defn_options: [compiler: EXLA],
        compile: [batch_size: 1]
      )

    # Audio in chunks of 1s, should give the same result as above
    audio =
      Path.join(@audio_dir, "librivox/46s_pcm_f32le_16000.bin")
      |> File.read!()
      |> binary_chunk_every(16000 * 4)
      |> Enum.map(&Nx.from_binary(&1, :f32))

    assert drop_avg_log_prob(Nx.Serving.run(serving, audio)) == %{
             chunks: [
               %{
                 text:
                   " An awakening from the book of Irish poetry part 1, read for LibriVox.org by Sonja. An awakening by Alice Pirlong. O spring will wake in the heart of me with the rapture of blown violets, when the green bud quickens on every tree to spring will wake in the heart of me, and queues of honey",
                 start_timestamp_seconds: nil,
                 end_timestamp_seconds: nil
               },
               %{
                 text:
                   " will reign on the lee, tangling the grasses in silver nets. Yes, spring will awaken the heart of me with the rapture of blown violets. End of an awakening, this recording is in the public domain.",
                 start_timestamp_seconds: nil,
                 end_timestamp_seconds: nil
               }
             ]
           }
  end

  test "long-form transcription with timestamps", ctx do
    %{
      model_info: model_info,
      featurizer: featurizer,
      tokenizer: tokenizer,
      generation_config: generation_config
    } = ctx

    serving =
      Bumblebee.Audio.speech_to_text_whisper(
        model_info,
        featurizer,
        tokenizer,
        generation_config,
        chunk_num_seconds: 30,
        defn_options: [compiler: EXLA],
        compile: [batch_size: 1],
        timestamps: :segments
      )

    audio =
      Path.join(@audio_dir, "librivox/46s_pcm_f32le_16000.bin")
      |> File.read!()
      |> Nx.from_binary(:f32)

    assert drop_avg_log_prob(Nx.Serving.run(serving, audio)) == %{
             chunks: [
               %{
                 text:
                   " An awakening from the book of Irish poetry part 1, read for LibriVox.org by Sonia.",
                 start_timestamp_seconds: 0.0,
                 end_timestamp_seconds: 7.0
               },
               %{
                 text: " An awakening by Alice Pirlong.",
                 start_timestamp_seconds: 7.0,
                 end_timestamp_seconds: 11.0
               },
               %{
                 text:
                   " O spring will wake in the heart of me with the rapture of blown violets, when the green bud",
                 start_timestamp_seconds: 11.0,
                 end_timestamp_seconds: 18.12
               },
               %{
                 text:
                   " quickens on every tree to spring will wake in the heart of me, and queues of honey will reign on the lee,",
                 start_timestamp_seconds: 18.12,
                 end_timestamp_seconds: 25.92
               },
               %{
                 text:
                   " tangling the grasses in silver nets. Yes, spring will awaken the heart of me",
                 start_timestamp_seconds: 25.92,
                 end_timestamp_seconds: 32.48
               },
               %{
                 text: " with the rapture of blown violets.",
                 start_timestamp_seconds: 32.48,
                 end_timestamp_seconds: 34.88
               },
               %{
                 text: " End of an awakening, this recording is in the public domain.",
                 start_timestamp_seconds: 36.96,
                 end_timestamp_seconds: 40.72
               }
             ]
           }
  end

  test "streaming without timestamps", ctx do
    %{
      model_info: model_info,
      featurizer: featurizer,
      tokenizer: tokenizer,
      generation_config: generation_config
    } = ctx

    serving =
      Bumblebee.Audio.speech_to_text_whisper(
        model_info,
        featurizer,
        tokenizer,
        generation_config,
        chunk_num_seconds: 30,
        defn_options: [compiler: EXLA],
        compile: [batch_size: 1],
        stream: true
      )

    audio =
      Path.join(@audio_dir, "librivox/46s_pcm_f32le_16000.bin")
      |> File.read!()
      |> Nx.from_binary(:f32)

    stream = Nx.Serving.run(serving, audio)

    assert drop_avg_log_prob(Enum.to_list(stream)) == [
             %{
               text:
                 " An awakening from the book of Irish poetry part 1, read for LibriVox.org by Sonja. An awakening by Alice Pirlong. O spring will wake in the heart of me with the rapture of blown violets, when the green bud quickens on every tree to spring will wake in the heart of me, and queues of honey",
               start_timestamp_seconds: nil,
               end_timestamp_seconds: nil
             },
             %{
               text:
                 " will reign on the lee, tangling the grasses in silver nets. Yes, spring will awaken the heart of me with the rapture of blown violets. End of an awakening, this recording is in the public domain.",
               start_timestamp_seconds: nil,
               end_timestamp_seconds: nil
             }
           ]
  end

  test "streaming with timestamps", ctx do
    %{
      model_info: model_info,
      featurizer: featurizer,
      tokenizer: tokenizer,
      generation_config: generation_config
    } = ctx

    serving =
      Bumblebee.Audio.speech_to_text_whisper(
        model_info,
        featurizer,
        tokenizer,
        generation_config,
        chunk_num_seconds: 30,
        defn_options: [compiler: EXLA],
        compile: [batch_size: 1],
        timestamps: :segments,
        stream: true
      )

    audio =
      Path.join(@audio_dir, "librivox/46s_pcm_f32le_16000.bin")
      |> File.read!()
      |> Nx.from_binary(:f32)

    stream = Nx.Serving.run(serving, audio)

    assert drop_avg_log_prob(Enum.to_list(stream)) == [
             %{
               text:
                 " An awakening from the book of Irish poetry part 1, read for LibriVox.org by Sonia.",
               start_timestamp_seconds: 0.0,
               end_timestamp_seconds: 7.0
             },
             %{
               text: " An awakening by Alice Pirlong.",
               start_timestamp_seconds: 7.0,
               end_timestamp_seconds: 11.0
             },
             %{
               text:
                 " O spring will wake in the heart of me with the rapture of blown violets, when the green bud",
               start_timestamp_seconds: 11.0,
               end_timestamp_seconds: 18.12
             },
             %{
               text:
                 " quickens on every tree to spring will wake in the heart of me, and queues of honey will reign on the lee,",
               start_timestamp_seconds: 18.12,
               end_timestamp_seconds: 25.92
             },
             %{
               text:
                 " tangling the grasses in silver nets. Yes, spring will awaken the heart of me",
               start_timestamp_seconds: 25.92,
               end_timestamp_seconds: 32.48
             },
             %{
               text: " with the rapture of blown violets.",
               start_timestamp_seconds: 32.48,
               end_timestamp_seconds: 34.88
             },
             %{
               text: " End of an awakening, this recording is in the public domain.",
               start_timestamp_seconds: 36.96,
               end_timestamp_seconds: 40.72
             }
           ]
  end

  # The exact value depends on the hardware
  defp drop_avg_log_prob(%{chunks: chunks}), do: %{chunks: drop_avg_log_prob(chunks)}

  defp drop_avg_log_prob(chunks) do
    for chunk <- chunks do
      {avg_log_prob, chunk} = Map.pop!(chunk, :avg_log_prob)
      assert avg_log_prob < 0
      chunk
    end
  end

  defp binary_chunk_every(binary, size), do: binary_chunk_every(binary, size, [])

  defp binary_chunk_every(binary, size, acc) do
    case binary do
      <<chunk::binary-size(^size), rest::binary>> ->
        binary_chunk_every(rest, size, [chunk | acc])

      <<>> ->
        Enum.reverse(acc)

      chunk ->
        Enum.reverse([chunk | acc])
    end
  end
end
