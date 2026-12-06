module TensorStream
  ##
  # Eager execution runtime.
  #
  # When a graph has eager execution enabled, every operation created
  # through Graph#add_op! is evaluated immediately against a persistent
  # evaluator context (values of already-evaluated ops stay cached in the
  # context, so chained ops never re-evaluate their inputs).
  #
  # Evaluated values are kept in the internal buffer representation on
  # the op (Tensor#raw_value); Tensor#value exposes the public nested
  # array representation.
  #
  # Gradient capture uses the Phase 2 tape: TensorStream.with_tape
  # attaches an Autodiff::Tape to the eager context, recording every
  # supported op as it executes.
  #
  class EagerRuntime
    # ops that must not auto-evaluate at creation time:
    # variable_v2 is a read of storage initialized separately
    SKIP_EVAL = %i[variable_v2].freeze

    # ops that write variable storage: the cached result of that
    # variable's read op must be dropped so subsequent reads observe
    # the new value
    MUTATING_OPS = [
      :assign, :assign_add, :assign_sub,
      :apply_gradient_descent, :apply_momentum, :apply_adadelta, :apply_adagrad,
      :apply_adam, :apply_rms_prop, :apply_centered_rms_prop,
    ].freeze

    attr_reader :session

    def initialize(graph)
      @graph = graph
      # eager evaluation deliberately pins the ruby evaluator: its value
      # pipeline (numo buffers, tape gradients, Tensor#raw_value) is
      # ruby-native, and foreign evaluator buffers (OpenCL) do not
      # interoperate with it
      @session = TensorStream::Session.new(:ruby)
      @context = nil
    end

    ##
    # Evaluate a freshly created op; caches the raw result on the node.
    def evaluate!(op)
      return if SKIP_EVAL.include?(op.operation)

      runtime_context
      session.run_in_context(op, @context)
      raw = @context[op.name]
      op.raw_value = raw
      invalidate_reads!(op) if MUTATING_OPS.include?(op.operation)
      raw
    end

    ##
    # Re-run an already evaluated op (used when its shape/data_type or
    # input values change after the first evaluation).
    def re_evaluate!(op)
      @context.delete(op.name) if @context
      evaluate!(op)
    end

    ##
    # Runs the block with the given Autodiff::Tape attached: every op
    # evaluated during the block is recorded for backprop.
    def with_tape(tape)
      runtime_context[:tape] = tape
      yield tape
    ensure
      @context[:tape] = nil if @context
    end

    # raw cached value of an eagerly evaluated op (nil if not evaluated)
    def raw_value(op)
      @context && @context[op.name]
    end

    private

    def runtime_context
      @context ||= {
        _cache: {},
        _options: {},
        profile: {step: 0, operations: {}},
      }
    end

    # drop cached variable_v2 reads after a mutating op runs: apply_*
    # ops write the target variable plus its optimizer slots, so any
    # cached read (target, slots, beta accumulators) may be stale.
    # Variable storage reads are cheap, so the safe move is dropping
    # all of them
    def invalidate_reads!(_op)
      @graph.nodes.each_value do |node|
        @context.delete(node.name) if node.operation.to_s == "variable_v2"
      end
    end
  end
end
