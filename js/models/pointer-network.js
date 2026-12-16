// The recurrent pointer network as a model for search.js (network graph: routing/models/pointer_network/export.py).
//
// It reads the OPTW observation (js/problems/optw.js). Its memory per beam is the LSTM state and the previous encoder
// output, which is fed back as the encoder's keys and, at the current node, as the decoder input.
//
// With skipClosed, each step sends the network only the places still open. The answer is the same up to float32
// rounding, because of three things that hold for this model and this problem, not for every one: the attention mask
// already hides closed places from open ones, a closed place never opens again (so nothing reads its encoder output
// later), and its probability is always 0.
(function (root) {
  const { select, zeros } = typeof module !== "undefined" ? require("../tensors.js") : root.tensors;
  const HIDDEN = 128;
  const GROUP = 16; // beams per call when skipping: each call is padded to its longest list of open places

  // initial: {h0, c0}, the learned initial LSTM state.
  function pointerNetwork(ort, session, initial, { skipClosed = false } = {}) {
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

    // run(), one group of beams at a time and without the closed places; the results come back in the usual shape,
    // with 0 for closed places. Beams are grouped by how many places they have open, to keep the padding small.
    async function runOpen(observation, memory, decoderInput) {
      const [beams, nodes] = observation.mask.dims;
      const mask = observation.mask.data;
      const open = Array.from({ length: beams }, (_, b) => {
        const list = [];
        for (let i = 0; i < nodes; i++) if (mask[b * nodes + i]) list.push(i);
        return list;
      });
      const order = [...open.keys()].sort((a, b) => open[a].length - open[b].length);
      const policy = new Float32Array(beams * nodes);
      const h = new Float32Array(beams * HIDDEN);
      const c = new Float32Array(beams * HIDDEN);
      const encoded = new Float32Array(beams * nodes * HIDDEN);

      for (let from = 0; from < beams; from += GROUP) {
        const group = order.slice(from, from + GROUP);
        const size = group.length;
        const places = open[group[size - 1]].length;
        // The open places' rows of a (B, N, columns) tensor, or of an (N, columns) one shared by all beams.
        const gather = (source, columns, shared) => {
          const data = new Float32Array(size * places * columns);
          group.forEach((b, x) => open[b].forEach((i, k) => {
            const at = ((shared ? 0 : b * nodes) + i) * columns;
            data.set(source.data.subarray(at, at + columns), (x * places + k) * columns);
          }));
          return tensor("float32", data, [size, places, columns]);
        };
        const adjacency = new Uint8Array(size * places * places);
        const groupMask = new Uint8Array(size * places);
        group.forEach((b, x) => {
          for (let k = 0; k < places; k++) adjacency[(x * places + k) * places + k] = 1; // padding attends to itself
          open[b].forEach((i, k) => {
            groupMask[x * places + k] = 1;
            open[b].forEach((j, l) => {
              adjacency[(x * places + k) * places + l] = observation.adjacency.data[(b * nodes + i) * nodes + j];
            });
          });
        });

        const out = await session.run({
          static: gather(observation.static, observation.static.dims[1], true),
          dynamic: gather(observation.dynamic, observation.dynamic.dims[2]),
          prev_enc: gather(memory.encoded, HIDDEN),
          adj_mask: tensor(observation.adjacency.type, adjacency, [size, places, places]),
          dec_input: select(ort, decoderInput, group),
          h: select(ort, memory.h, group),
          c: select(ort, memory.c, group),
          mask: tensor(observation.mask.type, groupMask, [size, places]),
          first: first(false),
        });

        group.forEach((b, x) => {
          h.set(out.h_out.data.subarray(x * HIDDEN, (x + 1) * HIDDEN), b * HIDDEN);
          c.set(out.c_out.data.subarray(x * HIDDEN, (x + 1) * HIDDEN), b * HIDDEN);
          open[b].forEach((i, k) => {
            const at = x * places + k;
            policy[b * nodes + i] = out.policy.data[at];
            encoded.set(out.enc.data.subarray(at * HIDDEN, (at + 1) * HIDDEN), (b * nodes + i) * HIDDEN);
          });
        });
      }

      return {
        policy: tensor("float32", policy, [beams, nodes]),
        h_out: tensor("float32", h, [beams, HIDDEN]),
        c_out: tensor("float32", c, [beams, HIDDEN]),
        enc: tensor("float32", encoded, [beams, nodes, HIDDEN]),
      };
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
        const decoderInput = tensor("float32", input, [beams, HIDDEN]);
        const out = skipClosed
          ? await runOpen(observation, memory, decoderInput)
          : await run(observation, memory, decoderInput, false);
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
