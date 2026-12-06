module TensorStream
  module Evaluator
    ##
    # Numo::NArray buffer support for the pure ruby evaluator.
    #
    # Evaluated tensor values inside the evaluator are flat, typed Numo
    # buffers for the numeric pipeline (constants, feeds, arithmetic,
    # matmul), instead of nested ruby arrays of boxed floats. Values are
    # converted at the boundaries:
    #
    #   - in:  constant materialization, placeholder feeds (NumoBuffer.for)
    #   - out: Session#run results (Session#recursive_eval), debug dumps,
    #          checkpoint packing, and the entry points of every array
    #          helper / non-migrated op (NumoBuffer.to_value)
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

      # unary kernels composed from Numo primitives. With buffer native
      # values these are a straight win (no boxing): exp/tanh/sigmoid on
      # 250k elements go from ~60-85ms ruby to single digit ms.
      # NOTE: transcendentals live in Numo::NMath (not NArray methods);
      # abs/floor/ceil are NArray methods.
      UNARY_OPS = {
        exp: ->(a) { Numo::NMath.exp(a) },
        log: ->(a) { Numo::NMath.log(a) },
        tanh: ->(a) { Numo::NMath.tanh(a) },
        tan: ->(a) { Numo::NMath.tan(a) },
        sin: ->(a) { Numo::NMath.sin(a) },
        cos: ->(a) { Numo::NMath.cos(a) },
        atan: ->(a) { Numo::NMath.atan(a) },
        asin: ->(a) { Numo::NMath.asin(a) },
        acos: ->(a) { Numo::NMath.acos(a) },
        sqrt: ->(a) { Numo::NMath.sqrt(a) },
        rsqrt: ->(a) { 1.0 / Numo::NMath.sqrt(a) },
        sigmoid: ->(a) { 1.0 / (1.0 + Numo::NMath.exp(-a)) },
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

        def buffer?(value)
          ENABLED && value.is_a?(Numo::NArray)
        end

        def binary_op?(op)
          BINARY_OPS.key?(op)
        end

        def unary_op?(op)
          UNARY_OPS.key?(op)
        end

        ##
        # Buffer -> nested ruby array (value boundary). Non buffers pass
        # through unchanged.
        def to_value(value)
          return value unless buffer?(value)

          value.to_a
        end

        ##
        # Nested ruby array of numbers -> typed buffer. Scalars, strings and
        # mixed/ragged data pass through unchanged (to_buffer raises on
        # those internally and is rescued to nil).
        def for(value)
          return value unless ENABLED

          to_buffer(value) || value
        end

        ##
        # Runs a binary elementwise kernel. Returns a buffer,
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
          buffer?(result) ? result : nil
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
          buffer?(result) ? result : nil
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

          na.dot(nb)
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
          return value.float_type? if buffer?(value)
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
