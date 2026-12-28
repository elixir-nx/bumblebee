defmodule Bumblebee.Text.GenerationTest do
  use ExUnit.Case, async: false

  import Bumblebee.TestHelpers

  @moduletag model_test_tags()

  test "decoder model" do
    assert {:ok, %{model: model, params: params, spec: spec}} =
             Bumblebee.load_model({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    {:ok, generation_config} =
      Bumblebee.load_generation_config({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    assert %Bumblebee.Text.Gpt2{architecture: :for_causal_language_modeling} = spec

    inputs = %{
      "input_ids" => Nx.tensor([[0, 0, 10, 20, 30, 40, 50, 60, 70, 80]]),
      "attention_mask" => Nx.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1]]),
      "seed" => Nx.tensor([0])
    }

    generation_config = Bumblebee.configure(generation_config, max_new_tokens: 3)

    generate = Bumblebee.Text.Generation.build_generate(model, spec, generation_config)
    %{token_ids: token_ids} = generate.(params, inputs)

    assert_equal(token_ids, Nx.tensor([[80, 80, 80]]))
  end

  test "uses the attention mask to distinguish padding from token id zero" do
    {:ok, %{model: model, params: params, spec: spec}} =
      Bumblebee.load_model({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    {:ok, config} =
      Bumblebee.load_generation_config({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    config = Bumblebee.configure(config, max_new_tokens: 2, eos_token_id: nil, pad_token_id: 0)
    generate = Bumblebee.Text.Generation.build_generate(model, spec, config)

    inputs = %{"input_ids" => Nx.tensor([[0, 0], [0, 0]]), "seed" => Nx.tensor([0, 1])}
    masked = Map.put(inputs, "attention_mask", Nx.tensor([[1, 1], [0, 0]]))

    assert_equal(generate.(params, masked).length, Nx.tensor([2, 0]))
    assert_equal(generate.(params, inputs).length, Nx.tensor([2, 2]))
  end

  test "encoder-decoder model" do
    assert {:ok, %{model: model, params: params, spec: spec}} =
             Bumblebee.load_model(
               {:hf, "hf-internal-testing/tiny-random-BartForConditionalGeneration"}
             )

    {:ok, generation_config} =
      Bumblebee.load_generation_config(
        {:hf, "hf-internal-testing/tiny-random-BartForConditionalGeneration"}
      )

    assert %Bumblebee.Text.Bart{architecture: :for_conditional_generation} = spec

    inputs = %{
      "input_ids" => Nx.tensor([[10, 20, 30, 40, 50, 60, 70, 80, 0, 0]]),
      "attention_mask" => Nx.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0]]),
      "seed" => Nx.tensor([0])
    }

    generation_config = Bumblebee.configure(generation_config, max_new_tokens: 3)

    generate = Bumblebee.Text.Generation.build_generate(model, spec, generation_config)
    %{token_ids: token_ids} = generate.(params, inputs)

    assert_equal(token_ids, Nx.tensor([[988, 988, 988]]))
  end

  test "encoder-decoder model and lower precision" do
    assert {:ok, %{model: model, params: params, spec: spec}} =
             Bumblebee.load_model(
               {:hf, "hf-internal-testing/tiny-random-BartForConditionalGeneration"},
               type: :f16
             )

    {:ok, generation_config} =
      Bumblebee.load_generation_config(
        {:hf, "hf-internal-testing/tiny-random-BartForConditionalGeneration"}
      )

    assert %Bumblebee.Text.Bart{architecture: :for_conditional_generation} = spec

    inputs = %{
      "input_ids" => Nx.tensor([[10, 20, 30, 40, 50, 60, 70, 80, 0, 0]]),
      "attention_mask" => Nx.tensor([[1, 1, 1, 1, 1, 1, 1, 1, 0, 0]]),
      "seed" => Nx.tensor([0])
    }

    generation_config = Bumblebee.configure(generation_config, max_new_tokens: 3)

    generate = Bumblebee.Text.Generation.build_generate(model, spec, generation_config)
    %{token_ids: token_ids} = generate.(params, inputs)

    assert_equal(token_ids, Nx.tensor([[988, 988, 988]]))
  end

  test "multiple end-of-sequence token ids" do
    assert {:ok, %{model: model, params: params, spec: spec}} =
             Bumblebee.load_model({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    {:ok, generation_config} =
      Bumblebee.load_generation_config({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    assert %Bumblebee.Text.Gpt2{architecture: :for_causal_language_modeling} = spec

    inputs = %{
      "input_ids" => Nx.tensor([[0, 0, 10, 20, 30, 40, 50, 60, 70, 80]]),
      "attention_mask" => Nx.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1]]),
      "seed" => Nx.tensor([0])
    }

    generation_config =
      Bumblebee.configure(generation_config, max_new_tokens: 3, eos_token_id: [0, 80])

    generate = Bumblebee.Text.Generation.build_generate(model, spec, generation_config)
    %{token_ids: token_ids} = generate.(params, inputs)

    assert_equal(token_ids, Nx.tensor([[80, 1023, 1023]]))
  end

  test "with stateful logits processor with different batch sizes" do
    assert {:ok, %{model: model, params: params, spec: spec}} =
             Bumblebee.load_model({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    {:ok, generation_config} =
      Bumblebee.load_generation_config({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    assert %Bumblebee.Text.Gpt2{architecture: :for_causal_language_modeling} = spec

    input_ids = Nx.tensor([[0, 0, 10, 20, 30, 40, 50, 60, 70, 80]])
    attention_mask = Nx.tensor([[0, 0, 1, 1, 1, 1, 1, 1, 1, 1]])
    seed = Nx.tensor([0])

    #########################################################
    # batch size of 1

    inputs = %{
      "input_ids" => input_ids,
      "attention_mask" => attention_mask,
      "seed" => seed
    }

    # We demonstrate the use of the state with the following example of a
    # stateful processor (see below). On the first iteration, it enforces the
    # given initial ID, then increments the token ID to be enforced on the
    # following iterations. The ID of the token to be enforced is passed on
    # between iterations using the logits_processor_state.

    generation_config = Bumblebee.configure(generation_config, max_new_tokens: 2)

    generate =
      Bumblebee.Text.Generation.build_generate(model, spec, generation_config,
        # ToDo Bumblee.configure()
        logits_processors: [
          Bumblebee.configure(Bumblebee.Text.GenerationTest.StatefulLogitsProcessing,
            initial_enforced_token_id: 79
          )
        ]
      )

    # The result without the logits processor would be, as with the first
    # decoder test above, [80, 80, 80].
    #
    # Now, with the processor below, we expect the sequence of [79, 80, 81 ..],
    # demonstrating the use of the state in a logits processor.

    %{token_ids: token_ids} =
      Nx.Defn.jit_apply(generate, [params, inputs], compiler: EXLA)

    assert_equal(token_ids[[0, 0]], 79)
    assert_equal(token_ids[[0, 1]], 80)

    #########################################################
    # batch size of 2

    inputs = %{
      "input_ids" => Nx.Batch.concatenate([input_ids, input_ids]),
      "attention_mask" => Nx.Batch.concatenate([attention_mask, attention_mask]),
      "seed" => Nx.Batch.concatenate([seed, seed])
    }

    # this is the same example as above, but with a batch size of 2.

    generation_config = Bumblebee.configure(generation_config, max_new_tokens: 3)

    generate =
      Bumblebee.Text.Generation.build_generate(model, spec, generation_config,
        logits_processors: [
          Bumblebee.configure(Bumblebee.Text.GenerationTest.StatefulLogitsProcessing,
            initial_enforced_token_id: 78
          )
        ]
      )

    %{token_ids: token_ids} =
      Nx.Defn.jit_apply(generate, [params, inputs], compiler: EXLA)

    # result without logit processor: 80, 80, 80

    # first entry in batch
    assert_equal(token_ids[[0, 0]], 78)
    assert_equal(token_ids[[0, 1]], 79)
    assert_equal(token_ids[[0, 2]], 80)

    # second entry in batch
    assert_equal(token_ids[[1, 0]], 78)
    assert_equal(token_ids[[1, 1]], 79)
    assert_equal(token_ids[[1, 2]], 80)
  end

  test "log probabilities" do
    assert {:ok, %{model: model, params: params, spec: spec}} =
             Bumblebee.load_model({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    {:ok, generation_config} =
      Bumblebee.load_generation_config({:hf, "hf-internal-testing/tiny-random-GPT2LMHeadModel"})

    input_ids = Nx.tensor([[10, 20, 30, 40], [50, 60, 70, 80]])

    inputs = %{
      "input_ids" => input_ids,
      "attention_mask" => Nx.broadcast(1, input_ids),
      "seed" => Nx.tensor([0, 1], type: :s64)
    }

    for strategy <- [
          %{type: :greedy_search},
          %{type: :multinomial_sampling},
          %{type: :contrastive_search, top_k: 4, alpha: 0.6}
        ] do
      generation_config =
        Bumblebee.configure(generation_config,
          max_new_tokens: 5,
          strategy: strategy,
          temperature: 0.5
        )

      generate =
        Bumblebee.Text.Generation.build_generate(model, spec, generation_config,
          output_log_probs: :raw,
          top_log_probs: 3
        )

      raw = Nx.Defn.jit_apply(generate, [params, inputs], compiler: EXLA)

      # We do a single pass with the whole sequence, where the logits at
      # each position correspond to the next token
      sequences = Nx.concatenate([input_ids, raw.token_ids], axis: 1)
      %{logits: logits} = Axon.predict(model, params, %{"input_ids" => sequences})
      logits = logits[[.., 3..-2//1]]

      log_probs = Axon.Activations.log_softmax(logits)
      token_ids = Nx.new_axis(raw.token_ids, -1)

      expected_log_prob =
        log_probs |> Nx.take_along_axis(token_ids, axis: -1) |> Nx.squeeze(axes: [-1])

      {expected_top_log_probs, expected_top_token_ids} = Nx.top_k(log_probs, k: 3)

      assert_all_close(raw.log_prob, expected_log_prob)
      assert_all_close(raw.top_log_probs, expected_top_log_probs)
      assert_equal(raw.top_token_ids, expected_top_token_ids)

      if strategy.type == :greedy_search do
        generate =
          Bumblebee.Text.Generation.build_generate(model, spec, generation_config,
            output_log_probs: :processed
          )

        processed = Nx.Defn.jit_apply(generate, [params, inputs], compiler: EXLA)

        # Temperature changes the probabilities but preserves the highest scoring token
        log_probs = logits |> Nx.divide(0.5) |> Axon.Activations.log_softmax()
        assert_equal(processed.token_ids, raw.token_ids)
        assert_all_close(processed.log_prob, Nx.reduce_max(log_probs, axes: [-1]))
      end
    end
  end

  defmodule StatefulLogitsProcessing do
    @moduledoc false

    import Nx.Defn

    @behaviour Bumblebee.Configurable
    @behaviour Bumblebee.LogitsProcessor

    options = [
      initial_enforced_token_id: [
        default: [],
        doc: "A token id to enforce on the first iteration"
      ]
    ]

    defstruct Bumblebee.Shared.option_defaults(options)

    @impl Bumblebee.Configurable
    def config(logits_processor, opts) do
      Bumblebee.Shared.put_config_attrs(logits_processor, opts)
    end

    @impl Bumblebee.LogitsProcessor
    def init(logits_processor, _init_context) do
      initial_enforced_token_id = Nx.tensor([logits_processor.initial_enforced_token_id])

      %{
        next_enforced_token_id: initial_enforced_token_id
      }
    end

    @impl Bumblebee.LogitsProcessor
    def process(_logits_processor, state, logits, _process_context) do
      next_enforced_token_id = state.next_enforced_token_id

      logits = enforce_token(logits, next_enforced_token_id)

      next_enforced_token_id = Nx.add(next_enforced_token_id, 1)

      state = put_in(state.next_enforced_token_id, next_enforced_token_id)

      {state, logits}
    end

    defnp enforce_token(logits, token_id) do
      logits
      |> Nx.fill(Nx.Constants.neg_infinity(), type: Nx.type(logits))
      |> Nx.indexed_put(token_id, Nx.tensor(0, type: Nx.type(logits)))
    end
  end
end
