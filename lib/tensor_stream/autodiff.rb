module TensorStream
  ##
  # Reverse mode autodiff with an operation tape.
  #
  # Unlike MathGradients (which symbolically builds a gradient program in
  # the graph), the tape records the ops that were *actually evaluated*
  # during a forward pass and walks them backwards running op-local
  # gradient kernels directly on the buffer values. No gradient graph is
  # constructed and forward values are never re-evaluated.
  #
  # This is the gradient path for eager execution. It requires the Numo
  # buffer representation and covers the core numeric ops; the symbolic
  # tf.gradients pipeline remains the default and supports everything
  # this module does not (conv, pooling, control flow, scatter, ...).
  #
  # Usage:
  #
  #   loss_val, grads = TensorStream.tape_gradients(loss, [w, b], feed_dict: {x => xs})
  #
  module Autodiff
    KERNELS = {}

    class << self
      ##
      # registers an op-local gradient kernel.
      #
      # block signature: call(grad_output, entry) -> [grad_input_0, ...]
      # where entry is a Tape::Entry (tensor, operation, options, input
      # values, output value) and nil means "no gradient for this input".
      def register_grad(op, &block)
        KERNELS[op.to_sym] = block
      end

      def kernel?(op)
        KERNELS.key?(op.to_sym)
      end

      def kernel(op)
        KERNELS[op.to_sym]
      end

      def enabled?
        Evaluator::NumoBuffer.enabled?
      end

      def buffer?(value)
        Evaluator::NumoBuffer.buffer?(value)
      end

      # flat typed buffer view of a value (scalars become 1 element
      # buffers; raises on non numeric data)
      def buffer(value)
        return Numo::DFloat[value.to_f] if value.is_a?(Numeric)

        b = Evaluator::NumoBuffer.to_buffer(value)
        raise NotImplementedError, "tape gradients need numeric values, got #{value.class}" if b.nil?

        b
      end

      def shape_of(value)
        return [] if value.is_a?(Numeric)
        return value.shape if buffer?(value)

        b = Evaluator::NumoBuffer.to_buffer(value)
        raise NotImplementedError, "tape gradients need numeric values, got #{value.class}" if b.nil?

        b.shape
      end

      ##
      # Sums a gradient back down to the shape of a broadcast forward
      # input (reverse of broadcasting). Note numo's sum(axis:) can
      # return a bare Float for singleton results, so every reduction
      # is re-wrapped.
      def unbroadcast(g, shape)
        g = buffer(g)
        return buffer(g.sum) if shape.empty?

        while g.ndim > shape.size
          g = buffer(g.sum(axis: 0))
        end

        shape.each_index do |i|
          if shape[i] == 1 && (g.shape[i] || 1) != 1
            g = buffer(g.sum(axis: i, keepdims: true))
          end
        end

        g = g.reshape(*shape) if g.shape != shape && g.size == shape.inject(1) { |a, b| a * b }
        g
      end

      ##
      # Expands a reduction gradient back out to the full pre-reduction
      # input shape. axis: nil, int or array (negative allowed), matching
      # the forward reduce op; g has the forward output shape.
      def unreduce(g, in_shape, axis)
        g = buffer(g)
        return g if g.shape == in_shape

        axis = normalize_axis(axis, in_shape)
        if axis.nil?
          return Numo::DFloat.zeros(*in_shape) + g if in_shape.size.positive?

          return g
        end

        dims = g.shape.dup
        b_shape = in_shape.each_index.collect { |i| axis.include?(i) ? 1 : dims.shift }
        Numo::DFloat.zeros(*in_shape) + g.reshape(*b_shape)
      end

      # normalize a reduce axis into a sorted index array (nil stays nil)
      def normalize_axis(axis, in_shape)
        return nil if axis.nil?

        axis = Evaluator::NumoBuffer.to_value(axis) if buffer?(axis)
        list = axis.is_a?(Array) ? axis.flatten : [axis]
        list = list.collect { |a| a = a.to_i; a < 0 ? in_shape.size - a.abs : a }
        list.sort
      end
    end

    ##
    # Records evaluated ops during a forward pass and backpropagates
    # through them.
    class Tape
      Entry = Struct.new(:tensor, :operation, :options, :input_values, :output)

      attr_reader :entries

      def initialize
        @entries = []
      end

      def record(tensor, input_values, output)
        @entries << Entry.new(tensor, tensor.operation.to_sym, tensor.options, input_values, output)
      end

      ##
      # Reverse accumulation from loss (seeded with ones of the loss
      # value shape). Returns one gradient value (nested ruby, scalars
      # unwrapped) per wrt tensor; raises when no gradient path exists.
      def gradients(loss, wrt, loss_value)
        unless Autodiff.enabled?
          raise NotImplementedError, "tape gradients require the numo-narray gem"
        end

        accum = {loss.name => seed(loss_value)}

        @entries.reverse_each do |entry|
          grad = accum[entry.tensor.name]
          next unless grad

          kernel = Autodiff.kernel(entry.operation)
          grads = kernel.call(grad, entry)

          entry.tensor.inputs.each_with_index do |input, i|
            next unless input.is_a?(TensorStream::Tensor)

            local = grads[i]
            next if local.nil?

            accum[input.name] = accum[input.name] ? accum[input.name] + local : local
          end
        end

        wrt.collect do |t|
          t = t.op if t.is_a?(TensorStream::Tensor)
          grad = accum[t.name]
          if grad.nil?
            raise "no tape gradient path to #{t.name} (unsupported op between #{loss.name} and it)"
          end

          TensorStream::Evaluator::NumoBuffer.to_value(grad).tap do |v|
            # match the scalar representation of the forward value
            v = v.first if v.is_a?(Array) && v.size == 1 && t.shape && t.shape.rank.zero?
          end
        end
      end

      private

      def seed(loss_value)
        return 1.0 if loss_value.is_a?(Numeric)

        shape = Autodiff.shape_of(loss_value)
        Numo::DFloat.zeros(*shape) + 1
      end
    end

    # ------------------------------------------------------------------
    # op-local gradient kernels (values are Numo buffers or ruby scalars)
    # ------------------------------------------------------------------

    Autodiff.register_grad(:add) do |g, e|
      a, b = e.input_values
      [Autodiff.unbroadcast(g, Autodiff.shape_of(a)), Autodiff.unbroadcast(g, Autodiff.shape_of(b))]
    end

    Autodiff.register_grad(:sub) do |g, e|
      a, b = e.input_values
      [Autodiff.unbroadcast(g, Autodiff.shape_of(a)), Autodiff.unbroadcast(-g, Autodiff.shape_of(b))]
    end

    Autodiff.register_grad(:mul) do |g, e|
      a, b = e.input_values
      [Autodiff.unbroadcast(g * b, Autodiff.shape_of(a)), Autodiff.unbroadcast(g * a, Autodiff.shape_of(b))]
    end

    Autodiff.register_grad(:div) do |g, e|
      a, b = e.input_values
      a = Autodiff.buffer(a)
      b = Autodiff.buffer(b)
      [Autodiff.unbroadcast(g / b, Autodiff.shape_of(a)), Autodiff.unbroadcast(-g * a / (b * b), Autodiff.shape_of(b))]
    end

    Autodiff.register_grad(:pow) do |g, e|
      a, b = e.input_values
      a = Autodiff.buffer(a)
      b = Autodiff.buffer(b)
      ga = g * b * a**(b - 1)
      gb = g * e.output * Numo::NMath.log(a)
      [Autodiff.unbroadcast(ga, Autodiff.shape_of(a)), Autodiff.unbroadcast(gb, Autodiff.shape_of(b))]
    end

    Autodiff.register_grad(:negate) { |g, _e| [-g] }
    Autodiff.register_grad(:neg) { |g, _e| [-g] }
    Autodiff.register_grad(:negative) { |g, _e| [-g] }

    Autodiff.register_grad(:square) do |g, e|
      [2 * g * e.input_values[0]]
    end

    Autodiff.register_grad(:reciprocal) do |g, e|
      a = Autodiff.buffer(e.input_values[0])
      [-g / (a * a)]
    end

    # unary ops: gradient from the recorded forward output
    Autodiff.register_grad(:exp) { |g, e| [g * e.output] }
    Autodiff.register_grad(:log) { |g, e| [g / e.input_values[0]] }
    Autodiff.register_grad(:sqrt) do |g, e|
      [g / (2 * e.output)]
    end
    Autodiff.register_grad(:rsqrt) do |g, e|
      [-0.5 * g * e.output**3]
    end
    Autodiff.register_grad(:tanh) do |g, e|
      [g * (1 - e.output * e.output)]
    end
    Autodiff.register_grad(:sigmoid) do |g, e|
      [g * e.output * (1 - e.output)]
    end
    Autodiff.register_grad(:sin) { |g, e| [g * Numo::NMath.cos(e.input_values[0])] }
    Autodiff.register_grad(:cos) { |g, e| [-g * Numo::NMath.sin(e.input_values[0])] }

    # relu is graph-defined as max(features, 0); on ties the forward
    # path ([t, u].max) keeps the first operand, so >= routes to a
    Autodiff.register_grad(:max) do |g, e|
      a = Autodiff.buffer(e.input_values[0])
      b = Autodiff.buffer(e.input_values[1])
      sa = Autodiff.shape_of(e.input_values[0])
      sb = Autodiff.shape_of(e.input_values[1])
      [Autodiff.unbroadcast(g * (a >= b).cast_to(Numo::DFloat), sa),
       Autodiff.unbroadcast(g * (b > a).cast_to(Numo::DFloat), sb)]
    end

    Autodiff.register_grad(:mat_mul) do |g, e|
      a = Autodiff.buffer(e.input_values[0])
      b = Autodiff.buffer(e.input_values[1])
      raise NotImplementedError, "tape mat_mul gradients are 2d only (got #{a.shape} x #{b.shape})" if a.ndim != 2 || b.ndim != 2

      ta = !!e.options[:transpose_a]
      tb = !!e.options[:transpose_b]

      grad_a = g.dot(tb ? b : b.transpose)
      grad_a = grad_a.transpose if ta

      grad_b = (ta ? a : a.transpose).dot(g)
      grad_b = grad_b.transpose if tb

      [grad_a, grad_b]
    end

    Autodiff.register_grad(:sum) do |g, e|
      a = e.input_values[0]
      axis = e.input_values.size > 1 ? e.input_values[1] : nil
      axis = nil if axis.nil? || (axis.is_a?(Array) && axis.empty?)
      [Autodiff.unreduce(g, Autodiff.shape_of(a), axis)]
    end

    Autodiff.register_grad(:mean) do |g, e|
      a = Autodiff.buffer(e.input_values[0])
      axis = e.input_values.size > 1 ? e.input_values[1] : nil
      axis = nil if axis.nil? || (axis.is_a?(Array) && axis.empty?)
      normalized = Autodiff.normalize_axis(axis, a.shape)
      count = normalized.nil? ? a.size : normalized.collect { |i| a.shape[i] }.inject(1) { |x, y| x * y }
      [Autodiff.unreduce(g, a.shape, axis) / count]
    end

    # ------------------------------------------------------------------
    # classification ops
    # ------------------------------------------------------------------

    # softmax is evaluated along the last axis:
    # dL/dx = y * (dL/dy - sum_last(dL/dy * y))
    Autodiff.register_grad(:softmax) do |g, e|
      y = Autodiff.buffer(e.output)
      gb = Autodiff.buffer(g)
      gb = Autodiff.unreduce(gb, y.shape, y.ndim - 1) if gb.shape != y.shape && !gb.isscalar
      gy = gb * y
      s = Autodiff.buffer(gy.sum(axis: y.ndim - 1, keepdims: true))
      [y * (gb - s)]
    end

    # log_softmax: dL/dx = g - exp(log_softmax(x)) * sum_last(g)
    Autodiff.register_grad(:log_softmax) do |g, e|
      out = Autodiff.buffer(e.output)
      gb = Autodiff.buffer(g)
      gb = Autodiff.unreduce(gb, out.shape, out.ndim - 1) if gb.shape != out.shape && !gb.isscalar
      s = Autodiff.buffer(gb.sum(axis: out.ndim - 1, keepdims: true))
      [gb - Numo::NMath.exp(out) * s]
    end

    # fused cross entropy: the evaluator already computes the exact
    # gradient row (softmax(logits) - label) as the tuple's second
    # output; dL/dlogits_row = dL/dloss_row * probs_row
    ce_grad = lambda do |g, e|
      outputs = e.output.is_a?(Evaluator::OutputGroup) ? e.output.outputs : e.output
      probs = Autodiff.buffer(outputs[1])
      gb = Autodiff.buffer(g)

      g_logits =
        if gb.shape == probs.shape
          gb * probs
        elsif gb.size == (probs.shape[0..-2].inject(1) { |a, b| a * b }) && probs.ndim > 1
          probs * gb.reshape(*(probs.shape[0..-2] + [1]))
        else
          gb * probs # scalar / single sample
        end

      [g_logits, nil]
    end
    Autodiff.register_grad(:softmax_cross_entropy_with_logits_v2, &ce_grad)
    Autodiff.register_grad(:softmax_cross_entropy_with_logits, &ce_grad)

    # ops whose evaluator returns an OutputGroup (gradient tuples are
    # routed to the producing op, index constants get no gradient)
    TUPLE_OPS = [
      :softmax_cross_entropy_with_logits_v2, :softmax_cross_entropy_with_logits,
      :sparse_softmax_cross_entropy_with_logits,
    ].freeze

    # tuple selection (OutputGroup[tuple_index]) and first-axis integer
    # indexing; the selected gradient routes to the producing op
    Autodiff.register_grad(:index) do |g, e|
      producer = e.tensor.inputs[0]
      idx = e.input_values[1]
      idx = Evaluator::NumoBuffer.to_value(idx) if buffer?(idx)
      idx = idx.first if idx.is_a?(Array)
      gb = Autodiff.buffer(g)

      if producer.respond_to?(:operation) && TUPLE_OPS.include?(producer.operation.to_sym)
        [gb, nil]
      elsif idx.is_a?(Integer) || idx.to_i == idx
        idx = idx.to_i
        inb = Autodiff.buffer(e.input_values[0])
        raise NotImplementedError, "tape index gradients are 2d tuple/array indexing only (got #{inb.shape})" if inb.ndim > 2

        g_in = Numo::DFloat.zeros(*inb.shape)
        if inb.ndim == 1
          g_in[idx] = gb[0]
        else
          g_in[idx, true] = Autodiff.unbroadcast(gb, inb.shape[1..-1])
        end
        [g_in, nil]
      else
        raise NotImplementedError, "tape index gradients support tuple selection and integer indexing only"
      end
    end

    Autodiff.register_grad(:reshape) do |g, e|
      shape = Autodiff.shape_of(e.input_values[0])
      [Autodiff.buffer(g).reshape(*shape)]
    end

    Autodiff.register_grad(:abs) do |g, e|
      x = Autodiff.buffer(e.input_values[0])
      sign = ((x > 0).cast_to(Numo::DFloat) - (x < 0).cast_to(Numo::DFloat))
      [Autodiff.buffer(g) * sign]
    end
  end
end
