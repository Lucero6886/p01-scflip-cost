"""src.decoders — lớp API ổn định cho các bộ giải mã của luận án.

Quy ước kiến trúc: THUẬT TOÁN sống trong code/polarlib (nơi có chuỗi kiểm
chứng 4 tầng + hàng rào hồi quy); src/decoders chỉ là adapter mỏng cung cấp
đường import ổn định cho scripts/paper. KHÔNG nhân bản thuật toán ở đây.
"""
from .scl import SCLBaseline  # noqa: F401
