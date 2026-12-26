"""Nạp onnxruntime trước mọi thứ khác: trên Windows, nạp nó sau scikit-learn thì DLL lỗi khởi tạo."""

import onnxruntime  # noqa: F401
