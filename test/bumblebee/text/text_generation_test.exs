defmodule Bumblebee.Text.TextGenerationTest do
  use ExUnit.Case, async: false

  import Bumblebee.TestHelpers

  @moduletag serving_test_tags()

  test "generates text with greedy generation" do
    {:ok, model_info} = Bumblebee.load_model({:hf, "JulesBelveze/t5-small-headline-generator"})
    {:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "JulesBelveze/t5-small-headline-generator"})

    {:ok, generation_config} =
      Bumblebee.load_generation_config({:hf, "JulesBelveze/t5-small-headline-generator"})

    article = """
    PG&E stated it scheduled the blackouts in response to forecasts for high \
    winds amid dry conditions. The aim is to reduce the risk of wildfires. \
    Nearly 800 thousand customers were scheduled to be affected by the shutoffs \
    which were expected to last through at least midday tomorrow.
    """

    generation_config = Bumblebee.configure(generation_config, max_new_tokens: 10)

    serving = Bumblebee.Text.generation(model_info, tokenizer, generation_config)

    assert %{results: [%{text: "PG&E plans blackouts to reduce"}]} =
             Nx.Serving.run(serving, article)
  end

  test "with :no_repeat_ngram_length" do
    {:ok, model_info} = Bumblebee.load_model({:hf, "openai-community/gpt2"})
    {:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "openai-community/gpt2"})
    {:ok, generation_config} = Bumblebee.load_generation_config({:hf, "openai-community/gpt2"})

    generation_config =
      Bumblebee.configure(generation_config, max_new_tokens: 12, no_repeat_ngram_length: 2)

    serving = Bumblebee.Text.generation(model_info, tokenizer, generation_config)

    # Without :no_repeat_ngram_length we get
    # %{results: [%{text: " to say, 'Well, I'm going to say,"}]}

    assert %{results: [%{text: " to say, 'Well, I'm going back to the"}]} =
             Nx.Serving.run(serving, "I was going")
  end

  test "sampling" do
    {:ok, model_info} = Bumblebee.load_model({:hf, "openai-community/gpt2"})
    {:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "openai-community/gpt2"})
    {:ok, generation_config} = Bumblebee.load_generation_config({:hf, "openai-community/gpt2"})

    generation_config =
      Bumblebee.configure(generation_config,
        max_new_tokens: 12,
        strategy: %{type: :multinomial_sampling}
      )

    serving = Bumblebee.Text.generation(model_info, tokenizer, generation_config)

    # Note that this is just a snapshot test, we do not use any
    # reference value, because of PRNG difference

    assert %{results: [%{text: " to give a speech to these execs. I don't"}]} =
             Nx.Serving.run(serving, %{text: "I was going", seed: 0})
  end

  test "contrastive search" do
    {:ok, model_info} = Bumblebee.load_model({:hf, "openai-community/gpt2"})
    {:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "openai-community/gpt2"})
    {:ok, generation_config} = Bumblebee.load_generation_config({:hf, "openai-community/gpt2"})

    generation_config =
      Bumblebee.configure(generation_config,
        max_new_tokens: 12,
        strategy: %{type: :contrastive_search, top_k: 4, alpha: 0.6}
      )

    serving = Bumblebee.Text.generation(model_info, tokenizer, generation_config)

    assert %{results: [%{text: " to say, 'Well, I don't know what you"}]} =
             Nx.Serving.run(serving, "I was going")
  end

  test "streaming text chunks" do
    {:ok, model_info} = Bumblebee.load_model({:hf, "JulesBelveze/t5-small-headline-generator"})
    {:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "JulesBelveze/t5-small-headline-generator"})

    {:ok, generation_config} =
      Bumblebee.load_generation_config({:hf, "JulesBelveze/t5-small-headline-generator"})

    article = """
    PG&E stated it scheduled the blackouts in response to forecasts for high \
    winds amid dry conditions. The aim is to reduce the risk of wildfires. \
    Nearly 800 thousand customers were scheduled to be affected by the shutoffs \
    which were expected to last through at least midday tomorrow.
    """

    generation_config = Bumblebee.configure(generation_config, max_new_tokens: 10)

    serving = Bumblebee.Text.generation(model_info, tokenizer, generation_config, stream: true)

    stream = Nx.Serving.run(serving, article)

    assert Enum.to_list(stream) == [
             %{text: "PG&E"},
             %{text: " plans"},
             %{text: " blackouts"},
             %{text: " to reduce"}
           ]

    # Raises when a batch is given
    assert_raise ArgumentError,
                 "this serving only accepts singular input when stream is enabled, call the serving with each input in the batch separately",
                 fn ->
                   Nx.Serving.run(serving, [article])
                 end
  end

  test "token summary" do
    {:ok, model_info} = Bumblebee.load_model({:hf, "openai-community/gpt2"})
    {:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "openai-community/gpt2"})
    {:ok, generation_config} = Bumblebee.load_generation_config({:hf, "openai-community/gpt2"})

    generation_config = Bumblebee.configure(generation_config, max_new_tokens: 8)

    serving = Bumblebee.Text.generation(model_info, tokenizer, generation_config)

    assert %{
             results: [
               %{
                 text: ", I am a man of light.",
                 token_summary: %{input: 2, output: 8, padding: 0}
               }
             ]
           } = Nx.Serving.run(serving, "Hello darkness")

    serving =
      Bumblebee.Text.generation(model_info, tokenizer, generation_config,
        compile: [batch_size: 1, sequence_length: 10]
      )

    # With padding

    assert %{
             results: [
               %{
                 text: ", I am a man of light.",
                 token_summary: %{input: 2, output: 8, padding: 8}
               }
             ]
           } = Nx.Serving.run(serving, "Hello darkness")

    # With streaming

    serving =
      Bumblebee.Text.generation(model_info, tokenizer, generation_config,
        compile: [batch_size: 1, sequence_length: 10],
        stream: true,
        stream_done: true
      )

    stream = Nx.Serving.run(serving, "Hello darkness")

    assert Enum.to_list(stream) == [
             %{text: ","},
             %{text: " I"},
             %{text: " am"},
             %{text: " a"},
             %{text: " man"},
             %{text: " of"},
             %{text: " light."},
             {:done, %{token_summary: %{input: 2, output: 8, padding: 8}}}
           ]
  end

  test "output tokens" do
    {:ok, model_info} =
      Bumblebee.load_model({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    {:ok, tokenizer} =
      Bumblebee.load_tokenizer({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    {:ok, generation_config} =
      Bumblebee.load_generation_config({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    # We use " am" as the end-of-sequence token, so that the second
    # sequence finishes early
    generation_config =
      Bumblebee.configure(generation_config,
        max_new_tokens: 4,
        eos_token_id: 843,
        strategy: %{type: :multinomial_sampling, top_k: 2}
      )

    opts = [output_tokens: true, output_log_probs: :processed, top_log_probs: 3]
    serving = Bumblebee.Text.generation(model_info, tokenizer, generation_config, opts)

    assert [
             %{results: [%{tokens: [token | _] = tokens}]},
             %{results: [%{tokens: [%{token_id: 843, token: " am"}]}]}
           ] = Nx.Serving.run(serving, [%{text: "cat", seed: 0}, %{text: "cat", seed: 1}])

    assert Enum.map(tokens, & &1.token) == ["at", "ood", " H", " H"]

    # Top tokens ruled out by the sampling are skipped
    assert %{
             token_id: 271,
             log_prob: log_prob,
             top_tokens: [
               %{token_id: 271, token: "at", log_prob: log_prob},
               %{token_id: 843, token: " am", log_prob: other_log_prob}
             ]
           } = token

    assert_in_delta log_prob, -0.6528, 1.0e-4
    assert_in_delta other_log_prob, -0.7352, 1.0e-4

    # An input with padding tokens only is not continued
    assert %{results: [%{tokens: []}]} = Nx.Serving.run(serving, "<|endoftext|><|endoftext|>")

    # With streaming

    serving =
      Bumblebee.Text.generation(model_info, tokenizer, generation_config, opts ++ [stream: true])

    assert [%{text: "atood", tokens: [token, _]}, %{text: " H H", tokens: [_, _]}] =
             serving |> Nx.Serving.run(%{text: "cat", seed: 0}) |> Enum.to_list()

    assert %{token_id: 271, top_tokens: [%{token_id: 271}, %{token_id: 843}]} = token
    assert_in_delta token.log_prob, -0.6528, 1.0e-4
  end

  test "output tokens with streaming" do
    {:ok, model_info} = Bumblebee.load_model({:hf, "openai-community/gpt2"})
    {:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "openai-community/gpt2"})
    {:ok, generation_config} = Bumblebee.load_generation_config({:hf, "openai-community/gpt2"})

    generation_config = Bumblebee.configure(generation_config, max_new_tokens: 8)

    serving =
      Bumblebee.Text.generation(model_info, tokenizer, generation_config,
        stream: true,
        output_tokens: true
      )

    # The output includes a space, a newline and a CJK character, each
    # of which ends a chunk differently
    stream = Nx.Serving.run(serving, "1. 中\n2. 中\n3.")

    assert Enum.to_list(stream) == [
             %{
               text: " 中",
               tokens: [%{token_id: 220, token: " "}, %{token_id: 40792, token: "中"}]
             },
             %{text: "\n", tokens: [%{token_id: 198, token: "\n"}]},
             %{text: "4.", tokens: [%{token_id: 19, token: "4"}, %{token_id: 13, token: "."}]},
             %{
               text: " 中",
               tokens: [%{token_id: 220, token: " "}, %{token_id: 40792, token: "中"}]
             },
             %{text: "\n", tokens: [%{token_id: 198, token: "\n"}]}
           ]
  end
end
