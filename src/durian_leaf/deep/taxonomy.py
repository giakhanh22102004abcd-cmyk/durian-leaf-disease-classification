"""Hệ nhãn thống nhất 16 lớp của bốn bộ dữ liệu.

- ``mendeley_v5``: sáu lớp lá (Bình Phước, Tiền Giang) - bộ dữ liệu của phiên bản 1, bản phát hành 5.
- ``vinhlong``: mười lớp bệnh / sâu hại chụp ngoài vườn (Vĩnh Long).
- ``durianldd`` và ``vndurleaf`` (thêm ở phiên bản 3, xem ``deep.external``): lá trên cây ở vườn Đông Nam Bộ và
  lá hái đặt trên nền trơn. DurianLDD mang thêm lớp thứ 16, rầy nhảy (``psyllid``). Mô hình bản 2 chỉ biết 15
  lớp đầu (``V2_CLASS_KEYS``); thứ tự 15 lớp đầu không đổi để chỉ số lớp của bản 2 vẫn đúng.

Hai bộ chỉ có **một** lớp chung: thán thư (``Leaf_Colletotrichum`` và ``Anthracnose`` cùng do nấm
*Colletotrichum* gây ra) nên được gộp thành một lớp. Mười bốn lớp còn lại mỗi lớp chỉ đến từ một nguồn -
điều này tạo ra nguy cơ mô hình "học nguồn ảnh" thay vì học bệnh, và được đo riêng ở bước đánh giá
(``evaluate.within_source_accuracy``).
"""

from __future__ import annotations

from dataclasses import dataclass

SOURCE_LEAF = "mendeley_v5"
SOURCE_FIELD = "vinhlong"
SOURCE_LDD = "durianldd"
SOURCE_VND = "vndurleaf"


@dataclass(frozen=True)
class DiseaseClass:
    key: str                 # khóa thống nhất dùng trong mã và trong mô hình
    name_vi: str             # tên hiển thị
    name_en: str
    agent: str               # tác nhân
    kind: str                # "nấm" | "tảo" | "côn trùng" | "sinh lý / phức hợp" | "khỏe"
    part: str                # bộ phận thường thấy triệu chứng
    sources: tuple[str, ...]
    symptom_vi: str
    action_vi: str           # hướng xử lý chung (không phải đơn thuốc)
    severity: int            # 0 = không bệnh ... 3 = cần xử lý gấp (mức ảnh hưởng kinh tế)


CLASSES: tuple[DiseaseClass, ...] = (
    DiseaseClass(
        "healthy", "Lá khỏe", "Healthy leaf", "-", "khỏe", "lá", (SOURCE_LEAF,),
        "Lá xanh tươi, phiến lá nguyên vẹn, không có vết bệnh.",
        "Không cần xử lý. Tiếp tục theo dõi định kỳ.", 0,
    ),
    DiseaseClass(
        "algal_spot", "Đốm rong (tảo)", "Algal leaf spot", "Cephaleuros virescens", "tảo", "lá", (SOURCE_LEAF,),
        "Các đốm tròn hơi nổi, màu nâu cam, xám hoặc xanh nhạt do tảo ký sinh trên mặt lá.",
        "Tỉa cành cho tán thông thoáng, giảm ẩm trong tán; cân nhắc thuốc gốc đồng theo khuyến cáo địa phương.", 1,
    ),
    DiseaseClass(
        "leaf_blight", "Cháy lá", "Leaf blight", "Nhiều tác nhân / chưa xác định", "sinh lý / phức hợp", "lá",
        (SOURCE_LEAF,),
        "Mảng lá khô, cháy từ mép hoặc chóp lá; do nhiều nguyên nhân hoặc chưa xác định rõ tác nhân.",
        "Kiểm tra nước tưới, phân bón, nắng gắt và rễ; gửi mẫu giám định nếu lan nhanh.", 2,
    ),
    DiseaseClass(
        "anthracnose", "Thán thư", "Anthracnose", "Colletotrichum spp.", "nấm", "lá, trái", (SOURCE_LEAF, SOURCE_FIELD),
        "Chóp lá và mép lá chuyển nâu sẫm, vết bệnh có các vòng đồng tâm; trên trái là đốm nâu đen lõm.",
        "Thu gom lá bệnh, tỉa tán; phun phòng trước các đợt mưa kéo dài theo khuyến cáo địa phương.", 2,
    ),
    DiseaseClass(
        "phomopsis_spot", "Đốm lá Phomopsis", "Phomopsis leaf spot", "Phomopsis durionis", "nấm", "lá", (SOURCE_LEAF,),
        "Đốm nhỏ cỡ đầu kim có quầng vàng, về sau phát triển thành dạng mắt cua.",
        "Vệ sinh vườn, hạn chế tưới phun lên tán vào chiều tối; phun phòng khi ra đọt non trong mùa mưa.", 1,
    ),
    DiseaseClass(
        "rhizoctonia_blight", "Cháy lá Rhizoctonia", "Rhizoctonia leaf blight", "Rhizoctonia solani", "nấm", "lá",
        (SOURCE_LEAF,),
        "Vết bệnh úng nước rồi chuyển nâu, lá dính vào nhau, có sợi nấm giăng như mạng nhện.",
        "Cắt bỏ cành lá bệnh, tỉa tán thấp sát đất, thoát nước tốt; xử lý sớm vì bệnh lây qua lá chạm nhau.", 3,
    ),
    DiseaseClass(
        "thrips", "Bọ trĩ", "Thrips", "Bọ trĩ (Thysanoptera)", "côn trùng", "lá non, trái non",
        (SOURCE_FIELD,),
        "Thấy bọ trĩ thân dài, màu vàng đến nâu trên lá, hoa; lá non cong, mép cháy nâu, trái non sần, có vệt nâu bạc. "
        "Ảnh của lớp này phần lớn là ảnh chụp cận con bọ trĩ.",
        "Theo dõi mật số lúc ra đọt và xổ nhụy; tưới phun rửa tán, luân phiên hoạt chất theo khuyến cáo.", 2,
    ),
    DiseaseClass(
        "stem_blight", "Đốm nâu, khô cành (stem blight)", "Stem blight", "Chưa nêu trong bộ dữ liệu", "chưa rõ tác nhân",
        "lá, cành", (SOURCE_FIELD,),
        "Lá có nhiều đốm nâu cam rải rác hoặc chạy dọc gân chính, cành mang lá bệnh khô dần. Mô tả theo ảnh mang "
        "nhãn 'stem blight' của bộ Vĩnh Long.",
        "Cắt bỏ cành, lá bệnh nặng và khử trùng dụng cụ; gửi mẫu giám định tác nhân trước khi chọn thuốc.", 2,
    ),
    DiseaseClass(
        "canker", "Loét lá, đốm viền vàng (canker)", "Canker", "Chưa nêu trong bộ dữ liệu", "chưa rõ tác nhân", "lá",
        (SOURCE_FIELD,),
        "Trên phiến lá có các đốm nâu sẫm nhỏ, tâm hơi lõm, bao quanh bởi quầng vàng. Mô tả theo ảnh mang nhãn "
        "'canker' của bộ Vĩnh Long (không phải thối loét trên thân).",
        "Tỉa lá bệnh nặng, giữ tán thông thoáng; gửi mẫu giám định tác nhân trước khi chọn thuốc.", 2,
    ),
    DiseaseClass(
        "pink_disease", "Nấm hồng", "Pink disease", "Erythricium salmonicolor (theo tên bệnh)", "nấm", "cành, thân",
        (SOURCE_FIELD,),
        "Cành, thân phủ lớp mảng trắng xám đến hồng nhạt, vỏ khô nứt, lá phía trên héo vàng.",
        "Cắt đốt cành bệnh nặng, quét thuốc gốc đồng lên cành; tỉa tán để giảm ẩm.", 3,
    ),
    DiseaseClass(
        "gummosis", "Nứt thân chảy nhựa", "Stem cracking and gummosis", "Phytophthora spp. / phức hợp", "nấm (oomycete)",
        "thân", (SOURCE_FIELD,),
        "Thân nứt dọc, chảy nhựa đông thành giọt; cây suy yếu dần.",
        "Kiểm tra vết nứt và vùng rễ, xử lý như thối loét thân; hạn chế úng và tổn thương cơ giới.", 3,
    ),
    DiseaseClass(
        "mealybug", "Rệp sáp", "Mealybug infestation", "Planococcus spp.", "côn trùng", "trái, cành, lá",
        (SOURCE_FIELD,),
        "Các cụm sáp trắng bám ở khe gai trái, cuống, cành non; thường kèm kiến và bồ hóng.",
        "Quản lý kiến, phun rửa bằng nước áp lực hoặc dầu khoáng; xử lý trước thu hoạch để giữ mẫu mã trái.", 2,
    ),
    DiseaseClass(
        "fruit_rot", "Thối trái", "Fruit rot", "Phytophthora palmivora", "nấm (oomycete)", "trái", (SOURCE_FIELD,),
        "Trên trái có vết nâu đen úng nước lan nhanh, có thể thấy tơ nấm trắng.",
        "Thu hủy trái bệnh, không để trái chạm đất; phun phòng trong mùa mưa. Ảnh hưởng trực tiếp sản lượng.", 3,
    ),
    DiseaseClass(
        "sooty_mold", "Bồ hóng", "Sooty mold", "Capnodium spp. (trên mật của rệp)", "nấm", "lá, trái",
        (SOURCE_FIELD,),
        "Lớp muội đen phủ trên mặt lá và trái, lau được; làm giảm quang hợp.",
        "Trị côn trùng chích hút (rệp sáp, rầy) là gốc; bồ hóng sẽ giảm theo.", 1,
    ),
    DiseaseClass(
        "yellow_leaf", "Vàng lá", "Yellow leaf disease", "Thối rễ (Phytophthora, Fusarium) / dinh dưỡng",
        "sinh lý / phức hợp", "lá, rễ", (SOURCE_FIELD,),
        "Lá vàng đồng loạt, rụng dần, đọt kém phát triển; thường gắn với rễ bị thối hoặc úng.",
        "Kiểm tra rễ và thoát nước trước khi bón phân; xử lý rễ nếu có thối.", 2,
    ),
    DiseaseClass(
        "psyllid", "Rầy nhảy (rầy phấn)", "Durian psyllid", "Allocaridara malayensis", "côn trùng", "đọt, lá non",
        (SOURCE_LDD,),
        "Rầy chích hút đọt và lá non làm lá biến dạng, không xòe được, có đốm vàng lõm li ti; lá lớn lên mang vết "
        "chích lỗ chỗ, đốm cháy nhỏ và dễ rụng. Rầy non tiết sáp trắng như phấn; mật rầy kéo theo bồ hóng. Mô tả theo "
        "quy trình của Cục Bảo vệ thực vật và ảnh lớp 'Allocaridara attack' của bộ DurianLDD.",
        "Theo dõi mỗi đợt ra đọt; điều khiển cho cây ra đọt tập trung; giữ thiên địch (bọ rùa, ong ký sinh); phun khi "
        "mật số cao theo khuyến cáo địa phương.", 2,
    ),
)

CLASS_KEYS: tuple[str, ...] = tuple(c.key for c in CLASSES)
CLASS_INFO: dict[str, DiseaseClass] = {c.key: c for c in CLASSES}
CLASS_INDEX: dict[str, int] = {key: i for i, key in enumerate(CLASS_KEYS)}
N_CLASSES = len(CLASSES)
V2_CLASS_KEYS: tuple[str, ...] = CLASS_KEYS[:15]     # mô hình bản 2 (bước 2-7 dùng đúng 15 lớp này)

# Nhãn gốc (tên thư mục) -> khóa thống nhất.
LEAF_FOLDER_TO_KEY: dict[str, str] = {
    "Leaf_Healthy": "healthy",
    "Leaf_Algal": "algal_spot",
    "Leaf_Blight": "leaf_blight",
    "Leaf_Colletotrichum": "anthracnose",
    "Leaf_Phomopsis": "phomopsis_spot",
    "Leaf_Rhizoctonia": "rhizoctonia_blight",
}
KEY_TO_LEAF_FOLDER: dict[str, str] = {v: k for k, v in LEAF_FOLDER_TO_KEY.items()}

# Tên thư mục của bộ Vĩnh Long được so khớp theo từ khóa (không phân biệt hoa thường, bỏ ký tự phân cách).
FIELD_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("thrip", "thrips"),
    ("stemblight", "stem_blight"),
    ("canker", "canker"),
    ("pink", "pink_disease"),
    ("gummosis", "gummosis"),
    ("crack", "gummosis"),
    ("mealybug", "mealybug"),
    ("anthracnose", "anthracnose"),
    ("fruitrot", "fruit_rot"),
    ("sooty", "sooty_mold"),
    ("yellow", "yellow_leaf"),
)


def field_folder_to_key(folder: str) -> str | None:
    """Khóa thống nhất của một thư mục lớp trong bộ Vĩnh Long; ``None`` nếu không nhận ra."""
    compact = "".join(ch for ch in folder.lower() if ch.isalnum())
    for keyword, key in FIELD_KEYWORDS:
        if keyword in compact:
            return key
    return None


def classes_of_source(source: str) -> tuple[str, ...]:
    """Các lớp có ảnh thuộc một nguồn dữ liệu."""
    return tuple(c.key for c in CLASSES if source in c.sources)
