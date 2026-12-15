// Small helpers on ONNX Runtime tensors.
(function (root) {
  // Rows `index` of a tensor whose first dimension is the beam.
  function select(ort, tensor, index) {
    const [, ...rest] = tensor.dims;
    const size = rest.reduce((a, b) => a * b, 1);
    const data = new tensor.data.constructor(index.length * size);
    index.forEach((row, i) => data.set(tensor.data.subarray(row * size, (row + 1) * size), i * size));
    return new ort.Tensor(tensor.type, data, [index.length, ...rest]);
  }

  const zeros = (ort, ...dims) => new ort.Tensor("float32", new Float32Array(dims.reduce((a, b) => a * b)), dims);

  const api = { select, zeros };
  if (typeof module !== "undefined") module.exports = api;
  else root.tensors = api;
})(typeof self !== "undefined" ? self : this);
