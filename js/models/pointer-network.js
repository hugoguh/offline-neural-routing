// The recurrent pointer network as a model for search.js (network graph: routing/models/pointer_network/export.py).
//
// It reads the OPTW observation (js/problems/optw.js). Its memory per beam is the LSTM state and the previous encoder
// output, which is fed back as the encoder's keys and, at the current node, as the decoder input.
(function (root) {
  const { select, zeros } = typeof module !== "undefined" ? require("../tensors.js") : root.tensors;
  const HIDDEN = 128;

  // initial: {h0, c0}, the learned initial LSTM state.
  function pointerNetwork(ort, session, initial) {
    const tensor = (type, data, dims) => new ort.Tensor(type, data, dims);
    const first = (value) => tensor("bool", Uint8Array.of(value ? 1 : 0), []);

    function repeat(once, beams) {
      const data = new Float32Array(beams * once.data.length);
      for (let b = 0; b < beams; b++) data.set(once.data, b * once.data.length);
      return tensor("float32", data, [beams, ...once.dims]);
    }

    function run(observation, memory, decoderInput, isFirst) {
      return session.run({
        static: repeat(observation.static, observation.mask.dims[0]), dynamic: observation.dynamic,
        prev_enc: memory.encoded, adj_mask: observation.adjacency, dec_input: decoderInput, h: memory.h, c: memory.c,
        mask: observation.mask, first: first(isFirst),
      });
    }

    return {
      // The extra first encoder pass of the official code, on its own input.
      async start(warmup) {
        const [, nodes] = warmup.mask.dims;
        const memory = {
          h: tensor("float32", Float32Array.from(initial.h0), [1, HIDDEN]),
          c: tensor("float32", Float32Array.from(initial.c0), [1, HIDDEN]),
          encoded: zeros(ort, 1, nodes, HIDDEN),
        };
        const out = await run(warmup, memory, zeros(ort, 1, HIDDEN), true);
        return { ...memory, encoded: out.enc };
      },
      async forward(observation, memory) {
        const [beams, nodes] = observation.mask.dims;
        const input = new Float32Array(beams * HIDDEN);
        for (let b = 0; b < beams; b++) {
          const at = (b * nodes + Number(observation.current.data[b])) * HIDDEN;
          input.set(memory.encoded.data.subarray(at, at + HIDDEN), b * HIDDEN);
        }
        const out = await run(observation, memory, tensor("float32", input, [beams, HIDDEN]), false);
        return { probabilities: out.policy.data, memory: { h: out.h_out, c: out.c_out, encoded: out.enc } };
      },
      keep: (memory, rows) =>
        ({ h: select(ort, memory.h, rows), c: select(ort, memory.c, rows), encoded: select(ort, memory.encoded, rows) }),
    };
  }

  const api = { pointerNetwork };
  if (typeof module !== "undefined") module.exports = api;
  else root.pointerNet = api;
})(typeof self !== "undefined" ? self : this);
