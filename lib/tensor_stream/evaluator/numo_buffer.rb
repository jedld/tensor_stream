module TensorStream
  module Evaluator
    ##
    # Optional Numo::NArray fast path for the pure ruby evaluator.
    #
    # Tensor values are plain nested ruby arrays of boxed numbers, which makes
    # elementwise ops and matmul slow and allocation heavy. This module
    # converts those values to flat, typed Numo buffers, runs the kernel,
    # and converts back at the op boundary, so the public value
    # representation is unchanged.
    #
    # Any unsupported input (strings, mismatched shapes, missing kernels)
    # returns nil and the caller falls back to the original ruby path.
    module NumoBuffer
      begin
        require "numo/narray"
        ENABLED = true
      rescue LoadError
        ENABLED = false
      end

      # binary kernels run directly on buffers, keyed by the tensor's actual
      # operation - note some registrations call call_vector_op with a
      # different kernel symbol (eg floor_div passes :div), so the tensor's
      # operation is the only safe key
      BINARY_OPS = {
        add: :+, sub: :-, mul: :*, div: :/, pow: :**,
      }.freeze

      # unary kernels composed from Numo primitives.
      #
      # NOTE: unary fast path is currently DISABLED (see UNARY_BUFFERED).
      # These tensors are already single-pass transforms, so the cost of
      # casting values into buffers and back (.to_a) cancels the kernel
      # win: bench shows exp 500x500 at 61ms pure ruby vs 74ms numo.
      # They become a win once tensor values are buffer native (no
      # to_a/cast round trip between chained ops).
      UNARY_BUFFERED = false

      UNARY_OPS = {
        exp: ->(a) { a.exp },
        log: ->(a) { a.log },
        tanh: ->(a) { a.tanh },
        tan: ->(a) { a.tan },
        sin: ->(a) { a.sin },
        cos: ->(a) { a.cos },
        atan: ->(a) { a.atan },
        asin: ->(a) { a.asin },
        acos: ->(a) { a.acos },
        sqrt: ->(a) { a.sqrt },
        rsqrt: ->(a) { 1.0 / a.sqrt },
        sigmoid: ->(a) { 1.0 / (1.0 + (-a).exp) },
        square: ->(a) { a * a },
        reciprocal: ->(a) { 1.0 / a },
        negate: ->(a) { -a },
        negative: ->(a) { -a },
        floor: ->(a) { a.floor },
        ceil: ->(a) { a.ceil },
      }.freeze

      class << self
        def enabled?
          ENABLED
        end

        def binary_op?(op)
          BINARY_OPS.key?(op)
        end

        def unary_op?(op)
          UNARY_BUFFERED && UNARY_OPS.key?(op)
        end

        ##
        # Runs a binary elementwise kernel. Returns a nested ruby array,
        # or nil when unsupported (caller must use the ruby fallback).
        def binary(op, a, b)
          return nil unless ENABLED

          kernel = BINARY_OPS[op]
          na = to_buffer(a)
          nb = to_buffer(b)
          return nil if na.nil? || nb.nil?
          return nil if na.is_a?(Numeric) && nb.is_a?(Numeric)

          # ruby integer division floors, numo integer division truncates
          # toward zero; pow on int buffers can also overflow where ruby
          # would promote to bignum - keep the ruby path for those
          if (op == :div || op == :pow) && !float_operand?(a) && !float_operand?(b)
            return nil
          end

          result = na.send(kernel, nb)
          result.is_a?(Numo::NArray) ? result.to_a : nil
        rescue StandardError
          nil
        end

        ##
        # Runs a unary elementwise kernel on an evaluated value.
        def unary(op, a)
          return nil unless ENABLED

          kernel = UNARY_OPS[op]
          na = to_buffer(a)
          return nil if kernel.nil? || na.nil? || na.is_a?(Numeric)

          result = kernel.call(na)
          result.is_a?(Numo::NArray) ? result.to_a : nil
        rescue StandardError
          nil
        end

        ##
        # 2d matrix multiply for the values of two evaluated matrices.
        def matmul(m_a, m_b)
          return nil unless ENABLED

          na = to_buffer(m_a)
          nb = to_buffer(m_b)
          return nil if na.nil? || nb.nil?
          return nil unless na.ndim == 2 && nb.ndim == 2

          na.dot(nb).to_a
        rescue StandardError
          nil
        end

        ##
        # Converts a nested ruby array of numbers into a typed Numo buffer.
        # Ruby scalars are passed through unchanged (Numo operators accept
        # them natively). Anything else becomes nil (unsupported).
        def to_buffer(value)
          return nil unless ENABLED

          case value
          when Numo::NArray
            value
          when Numeric
            value
          when Array
            klass = float_array?(value) ? Numo::DFloat : Numo::Int32
            klass.cast(value)
          end
        rescue StandardError
          nil
        end

        private

        def float_operand?(value)
          return true if value.is_a?(Float)
          return float_array?(value) if value.is_a?(Array)

          false
        end

        # true if any leaf is a float (mixed int/float arrays use float64,
        # matching the existing boxed ruby semantics)
        def float_array?(value)
          value.each do |v|
            return true if v.is_a?(Float)
            return float_array?(v) if v.is_a?(Array)
            return false if v.is_a?(String)
          end
          false
        end
      end
    end
  end
end
