"""What every exported ONNX file needs before it is shared."""

from pathlib import Path

import onnx

# Set in every export, so that a newer PyTorch cannot change it by itself.
OPSET = 20


def strip_metadata(path: Path) -> None:
    """Remove the exporter's debugging notes, which include the source paths of the computer that ran it."""
    proto = onnx.load(str(path))

    def clear(message):
        for field, value in message.ListFields():
            if field.name in ("metadata_props", "doc_string"):
                message.ClearField(field.name)
            elif field.type == field.TYPE_MESSAGE:
                for item in [value] if hasattr(value, "ListFields") else value:
                    clear(item)

    clear(proto)
    onnx.save(proto, str(path))
