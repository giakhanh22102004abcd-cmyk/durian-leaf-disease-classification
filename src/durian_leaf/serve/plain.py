"""Lời nói cho người trồng sầu riêng.

Mọi chữ mà trang web hiển thị về bệnh, độ chắc, thời tiết và việc cần làm đều lấy từ tệp này: tên bệnh theo cách
gọi ở vườn, vì sao cây bị, dấu hiệu nhận biết, việc nên làm, gấp hay chưa. Ở đây không có tên khoa học, tên lớp
tiếng Anh hay thuật ngữ của mô hình; những thứ đó nằm ở ``deep.taxonomy``, ``env.risk`` và trong báo cáo kỹ thuật.

Tệp này chỉ đổi **cách nói**, không đổi **cách quyết định**: mức gấp vẫn do ``env.risk.advise`` tính, ngưỡng chắc
vẫn lấy từ thẻ mô hình. Việc nên làm là hướng xử lý chung, không phải đơn thuốc.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..deep.taxonomy import CLASS_INFO


@dataclass(frozen=True)
class PlainClass:
    name: str                   # tên gọi ở vườn
    group: str                  # nhóm nguyên nhân, nói bằng lời thường
    part: str                   # thường thấy ở đâu trên cây
    cause: str                  # vì sao cây bị
    signs: str                  # dấu hiệu để đối chiếu trên cây
    actions: tuple[str, ...]    # việc nên làm, theo thứ tự


FUNGUS, PEST, ALGAE, CARE, UNKNOWN, HEALTHY = (
    "Bệnh do nấm", "Sâu hại", "Do rong bám trên lá", "Do thời tiết, chăm sóc hoặc rễ yếu", "Chưa rõ nguyên nhân",
    "Cây khỏe",
)

PLAIN: dict[str, PlainClass] = {
    "healthy": PlainClass(
        "Lá khỏe", HEALTHY, "lá",
        "Không thấy dấu hiệu bệnh hay sâu hại trên ảnh này.",
        "Lá xanh đều, bóng, phiến lá lành lặn, không có đốm hay mảng khô.",
        (
            "Chưa cần xử lý gì.",
            "Thăm vườn đều, mỗi tuần xem lại lá non và mặt dưới lá.",
            "Giữ tán thông thoáng, vườn thoát nước tốt để bệnh khó phát sinh.",
        ),
    ),
    "algal_spot": PlainClass(
        "Đốm rong", ALGAE, "lá",
        "Do một loại rong (tảo) sống bám trên mặt lá. Rong mọc mạnh khi vườn ẩm, mưa nhiều, tán rậm và thiếu nắng.",
        "Đốm tròn hơi nổi như nhung, màu cam gỉ sắt, xám hoặc xanh nhạt, nằm rải rác trên mặt lá già.",
        (
            "Tỉa cành cho tán thông thoáng, để nắng chiếu được vào trong tán.",
            "Dọn cỏ, khơi rãnh thoát nước cho vườn bớt ẩm.",
            "Bón phân cân đối để cây khỏe, lá dày.",
            "Nếu đốm lan nhiều, hỏi cán bộ kỹ thuật về thuốc gốc đồng và cách phun.",
        ),
    ),
    "leaf_blight": PlainClass(
        "Cháy lá", CARE, "lá",
        "Thường do cây bị sốc: nắng gắt, thiếu nước, bón phân hoặc phun thuốc quá tay, hoặc rễ yếu vì đất úng. "
        "Đôi khi do nấm. Chỉ nhìn ảnh thì chưa tách được các nguyên nhân này.",
        "Mép lá hoặc chóp lá khô, cháy nâu thành mảng; phần còn lại của lá vẫn xanh.",
        (
            "Xem lại nước tưới: đất đang khô nứt hay đang úng nước?",
            "Nhớ lại gần đây có bón phân, phun thuốc đậm hoặc phun lúc nắng gắt không.",
            "Bới nhẹ đất quanh gốc xem rễ tơ còn trắng hay đã thâm đen.",
            "Nếu cháy lan nhanh sang nhiều cây, mang lá bệnh đến trạm bảo vệ thực vật để xem.",
        ),
    ),
    "anthracnose": PlainClass(
        "Thán thư", FUNGUS, "lá, trái",
        "Do nấm. Nấm lây theo nước mưa bắn từ lá bệnh sang lá lành, nên bệnh nặng lên vào những đợt mưa kéo dài, "
        "khi vườn ẩm và tán rậm.",
        "Chóp lá và mép lá khô nâu, trên vết bệnh có các vòng tròn lồng vào nhau. Trên trái là đốm nâu đen hơi lõm.",
        (
            "Thu gom lá, trái bệnh đã rụng, đem ra khỏi vườn để tiêu hủy.",
            "Tỉa cành cho tán thông thoáng, mau khô sau mưa.",
            "Không tưới phun lên tán vào chiều tối.",
            "Trước các đợt mưa dài, hỏi cán bộ kỹ thuật về thuốc phòng nấm phù hợp.",
        ),
    ),
    "phomopsis_spot": PlainClass(
        "Đốm lá", FUNGUS, "lá",
        "Do nấm. Nấm sống sẵn trên lá già và lây lên đọt non nhờ nước mưa, nặng nhất khi cây ra đọt trong mùa mưa.",
        "Đốm nhỏ như đầu kim, quanh đốm có quầng vàng. Về sau đốm lớn dần, giữa đốm khô màu nâu xám.",
        (
            "Dọn lá rụng, giữ vườn sạch.",
            "Không tưới phun lên tán vào chiều tối.",
            "Bón phân cân đối, tránh thừa đạm làm lá mềm yếu.",
            "Khi cây ra đọt non trong mùa mưa, hỏi cán bộ kỹ thuật về việc phun phòng.",
        ),
    ),
    "rhizoctonia_blight": PlainClass(
        "Cháy lá chết ngọn", FUNGUS, "lá, ngọn",
        "Do nấm sống trong đất và trên xác lá mục. Khi mưa ẩm, nấm leo lên tán và lây rất nhanh từ lá này sang lá kia "
        "ở chỗ các lá chạm nhau.",
        "Lá có mảng úng nước như bị dội nước sôi rồi khô nâu. Các lá dính vào nhau, có sợi tơ nấm giăng như mạng nhện. "
        "Nặng thì khô cả chùm lá, chết ngọn.",
        (
            "Cắt bỏ ngay cành, lá bệnh, đem ra khỏi vườn để tiêu hủy.",
            "Tỉa bỏ cành thấp sát mặt đất, dọn lá mục dưới gốc.",
            "Khơi rãnh cho vườn thoát nước nhanh.",
            "Bệnh lây nhanh: liên hệ cán bộ kỹ thuật sớm để chọn thuốc và cách phun.",
        ),
    ),
    "thrips": PlainClass(
        "Bọ trĩ", PEST, "lá non, hoa, trái non",
        "Do bọ trĩ, một loài côn trùng rất nhỏ chích hút nhựa lá non, hoa và trái non. Bọ trĩ sinh sôi nhanh khi trời "
        "khô nóng, ít mưa.",
        "Lá non cong, mép lá cháy nâu; trái non sần sùi, có vệt nâu bạc. Nhìn kỹ thấy con nhỏ thân dài, màu vàng đến "
        "nâu, bò trên lá và hoa.",
        (
            "Thăm vườn kỹ lúc cây ra đọt và xổ nhụy; gõ đọt lên tờ giấy trắng để xem bọ trĩ nhiều hay ít.",
            "Tưới phun mạnh lên tán vào buổi sáng để rửa trôi bớt.",
            "Nếu bọ trĩ nhiều, hỏi cán bộ kỹ thuật về thuốc và cách đổi thuốc luân phiên để bọ trĩ không lờn thuốc.",
        ),
    ),
    "stem_blight": PlainClass(
        "Đốm nâu, khô cành", UNKNOWN, "lá, cành",
        "Chưa xác định chắc được nguyên nhân chỉ qua ảnh. Kiểu đốm nâu kèm khô cành như thế này thường do nấm, "
        "phát triển khi vườn ẩm ướt kéo dài.",
        "Lá có nhiều đốm nâu cam rải rác hoặc chạy dọc gân chính; cành mang lá bệnh khô dần.",
        (
            "Cắt bỏ cành, lá bệnh nặng; lau kéo cắt bằng cồn sau mỗi cây.",
            "Giữ tán thông thoáng, vườn thoát nước tốt.",
            "Mang cành, lá bệnh đến trạm bảo vệ thực vật hoặc nhờ cán bộ kỹ thuật xem để biết đúng nguyên nhân "
            "trước khi mua thuốc.",
        ),
    ),
    "canker": PlainClass(
        "Loét lá, đốm viền vàng", UNKNOWN, "lá",
        "Chưa xác định chắc được nguyên nhân chỉ qua ảnh. Đốm có viền vàng như thế này thường do nấm hoặc vi khuẩn, "
        "lây khi mưa nhiều và lá ướt lâu.",
        "Trên lá có các đốm nâu sẫm nhỏ, giữa đốm hơi lõm, quanh đốm có viền vàng.",
        (
            "Tỉa bỏ lá bệnh nặng, giữ tán thông thoáng.",
            "Không tưới phun lên tán vào chiều tối.",
            "Nhờ cán bộ kỹ thuật xem trực tiếp để biết đúng nguyên nhân trước khi mua thuốc.",
        ),
    ),
    "pink_disease": PlainClass(
        "Nấm hồng", FUNGUS, "cành, thân",
        "Do nấm bám trên cành và thân. Nấm phát triển mạnh vào mùa mưa, ở những cành nằm trong tán rậm, ẩm, thiếu nắng.",
        "Cành hoặc thân có lớp mảng trắng xám rồi chuyển hồng nhạt, vỏ khô nứt; lá trên cành đó héo vàng.",
        (
            "Cắt bỏ cành bệnh nặng, cắt lùi vào phần cành còn khỏe, đem tiêu hủy.",
            "Tỉa tán cho nắng chiếu vào cành.",
            "Hỏi cán bộ kỹ thuật về việc quét thuốc gốc đồng lên vết bệnh và vết cắt.",
            "Bệnh làm chết cành: nên xử lý sớm.",
        ),
    ),
    "gummosis": PlainClass(
        "Nứt thân, chảy nhựa (xì mủ)", FUNGUS, "thân, gốc",
        "Thường do nấm sống trong đất tấn công thân và rễ khi mưa nhiều, đất úng, gốc ẩm. Vết trầy xước trên thân "
        "làm bệnh dễ vào hơn.",
        "Thân nứt dọc, nhựa chảy ra đọng thành giọt màu nâu; cạo lớp vỏ thấy phần gỗ bên trong thâm nâu. Cây yếu dần.",
        (
            "Kiểm tra kỹ quanh gốc và thân của cả các cây gần đó.",
            "Khơi rãnh thoát nước, không để nước đọng quanh gốc.",
            "Tránh làm trầy xước thân khi làm cỏ, bón phân.",
            "Bệnh có thể làm chết cây: liên hệ cán bộ kỹ thuật sớm để được hướng dẫn xử lý vết bệnh.",
        ),
    ),
    "mealybug": PlainClass(
        "Rệp sáp", PEST, "trái, cành non, lá",
        "Do rệp sáp, loài côn trùng phủ lớp sáp trắng, chích hút nhựa cây. Kiến tha rệp đi khắp cây; rệp sinh sôi "
        "mạnh khi trời khô nóng.",
        "Các cụm trắng như bông bám ở khe gai trái, cuống trái, cành non. Thường có kiến bò quanh và lớp muội đen "
        "(bồ hóng) đi kèm.",
        (
            "Diệt kiến và ngăn kiến leo lên cây.",
            "Phun nước mạnh để rửa trôi rệp.",
            "Hỏi cán bộ kỹ thuật về dầu khoáng hoặc thuốc phù hợp, nhất là khi gần thu hoạch.",
            "Xử lý trước thu hoạch để trái sạch, đẹp mã.",
        ),
    ),
    "fruit_rot": PlainClass(
        "Thối trái", FUNGUS, "trái",
        "Do nấm từ đất bắn lên trái theo nước mưa. Bệnh nặng khi mưa nhiều, vườn ẩm, trái nằm thấp gần mặt đất.",
        "Trên trái có vết nâu đen úng nước, lan rất nhanh; có thể thấy lớp tơ nấm trắng trên vết bệnh.",
        (
            "Hái bỏ trái bệnh, đem ra khỏi vườn để tiêu hủy, không vứt dưới gốc.",
            "Không để trái chạm đất; tỉa bớt cành mang trái quá thấp.",
            "Khơi rãnh thoát nước, giữ vườn khô ráo.",
            "Bệnh làm mất trái trực tiếp: liên hệ cán bộ kỹ thuật sớm về việc phun phòng trong mùa mưa.",
        ),
    ),
    "sooty_mold": PlainClass(
        "Bồ hóng", FUNGUS, "lá, trái",
        "Do nấm đen mọc trên chất ngọt mà rệp sáp, rầy thải ra. Nấm không ăn vào lá; có bồ hóng nghĩa là trên cây "
        "đang có rệp hoặc rầy.",
        "Lớp muội đen như khói phủ trên mặt lá và trái, lấy tay lau thì sạch.",
        (
            "Tìm và trị rệp sáp, rầy trên cây: hết rệp thì bồ hóng tự hết.",
            "Diệt kiến, vì kiến nuôi và tha rệp đi.",
            "Phun nước rửa lá để lá nhận đủ nắng.",
        ),
    ),
    "yellow_leaf": PlainClass(
        "Vàng lá", CARE, "lá, rễ",
        "Thường do bộ rễ bị thối hoặc ngạt vì đất úng sau mưa lớn, nên cây không hút được nước và phân. Cũng có thể "
        "do thiếu dinh dưỡng.",
        "Lá vàng đồng loạt rồi rụng dần, đọt non ra yếu hoặc không ra.",
        (
            "Bới nhẹ đất quanh gốc xem rễ: rễ khỏe màu trắng ngà, rễ thối màu nâu đen và dễ tuột vỏ.",
            "Khơi rãnh thoát nước ngay nếu vườn đang đọng nước.",
            "Khoan bón phân cho đến khi biết rễ còn khỏe; rễ đang thối mà bón phân thì cây nặng thêm.",
            "Nếu rễ thối, hỏi cán bộ kỹ thuật cách xử lý rễ.",
        ),
    ),
    "psyllid": PlainClass(
        "Rầy nhảy (rầy phấn)", PEST, "đọt, lá non",
        "Do rầy nhảy, một loài côn trùng nhỏ chích hút nhựa đọt và lá non. Rầy tăng mạnh mỗi đợt cây ra đọt non, nhất "
        "là khi đọt ra lai rai, không đều.",
        "Lá non quăn, không xòe được, có nhiều đốm vàng lõm li ti. Lá lớn lên mang vết chích lỗ chỗ, đốm cháy nhỏ và dễ "
        "rụng. Mặt lá non có rầy non phủ sợi sáp trắng như phấn; lá có thể bị muội đen bám.",
        (
            "Thăm vườn kỹ mỗi đợt cây ra đọt; lật mặt dưới lá non xem có rầy non phủ sáp trắng không.",
            "Tỉa cành, bón phân, tưới nước cho cây ra đọt tập trung một lượt, rầy khó nối lứa.",
            "Giữ bọ rùa, ong ký sinh trong vườn: chưa cần thì chưa phun thuốc trừ sâu.",
            "Nếu nhiều đọt bị hại, hỏi cán bộ kỹ thuật về thuốc và lúc phun theo đợt ra đọt.",
        ),
    ),
}

@dataclass(frozen=True)
class Reason:
    """Một lý do thường gặp làm cây bị như vậy: do đâu, thiếu gì, và cách tự kiểm tra ngoài vườn.

    ``when`` / ``against``: các dữ kiện (xem ``FACT_WORDS``) ủng hộ hoặc đi ngược lại lý do này.
    ``act``: việc riêng nên làm nếu đúng là lý do này. Chỉ viết khi danh sách việc chung của tình trạng chưa nói tới;
    chỉ được thêm vào "Nên làm gì" khi lý do hợp với dữ kiện (xem ``reason_actions``).
    """

    title: str
    text: str
    check: str
    when: tuple[str, ...] = ()
    against: tuple[str, ...] = ()
    act: str = ""


REASONS: dict[str, tuple[Reason, ...]] = {
    "healthy": (),
    "algal_spot": (
        Reason(
            "Thiếu nắng và gió trong tán",
            "Tán rậm giữ ẩm cả ngày, rong có chỗ bám và mọc lan trên mặt lá.",
            "Đứng dưới gốc nhìn lên: nếu gần như không thấy trời qua tán là tán đang quá rậm.",
            when=("dense",), against=("open",),
        ),
        Reason(
            "Vườn ẩm, mưa nhiều",
            "Lá ướt lâu ngày là lúc rong sinh sôi và lây sang lá khác.",
            "Sau cơn mưa nửa ngày mà lá trong tán vẫn còn ướt, mặt đất còn đọng nước.",
            when=("rainy", "soggy",), against=("norain",),
        ),
        Reason(
            "Cây yếu, thiếu phân",
            "Cây thiếu dinh dưỡng thì lá mỏng, lâu thay lá, rong bám trên lá già ngày càng nhiều.",
            "Lá nhỏ, mỏng, màu nhạt; đã lâu vườn chưa được bón phân.",
            when=("fed_long",), against=("fed_recent",),
        ),
    ),
    "leaf_blight": (
        Reason(
            "Thiếu nước, nắng gắt",
            "Trời nắng nóng mà tưới không đủ thì lá mất nước nhanh hơn rễ hút lên, nên khô cháy từ mép và chóp lá vào.",
            "Bới đất sâu một gang tay: đất khô, bở, nắm lại không thành nắm.",
            when=("norain", "hot", "drysoil",), against=("soggy", "moist", "rainy",),
            act="tưới đẫm vào sáng sớm hoặc chiều mát, tưới đều mỗi ngày trong mùa khô; phủ rơm, cỏ khô quanh gốc "
                "để giữ ẩm.",
        ),
        Reason(
            "Rễ yếu vì đất úng",
            "Rễ ngâm nước lâu bị ngạt và thối, không đưa được nước lên lá. Vì vậy lá vẫn khô dù đất đang ướt.",
            "Đất quanh gốc sũng nước, có mùi hôi; rễ tơ thâm đen, dễ tuột vỏ.",
            when=("soggy", "rainy",), against=("drysoil",),
            act="khơi rãnh cho nước rút ngay, tạm ngưng tưới và chưa bón phân cho tới khi rễ tơ mới mọc lại.",
        ),
        Reason(
            "Bón phân hoặc phun thuốc quá tay",
            "Bón quá nhiều phân một lần, hoặc pha thuốc quá đậm, phun lúc nắng gắt làm cháy rễ và cháy lá.",
            "Lá cháy xuất hiện vài ngày sau một lần bón phân hoặc phun thuốc, và cháy đồng loạt trên nhiều cây.",
            when=("fed_recent", "sprayed",), against=(),
            act="tưới đẫm nước quanh gốc để rửa bớt phân; lần sau chia nhỏ phân ra bón nhiều lần, pha thuốc đúng "
                "liều ghi trên bao bì và phun lúc chiều mát.",
        ),
        Reason(
            "Thiếu kali",
            "Cây thiếu kali thì mép lá già vàng rồi khô cháy, rõ nhất khi cây đang nuôi trái.",
            "Cháy bắt đầu ở lá già phía dưới, đi từ mép lá vào trong; lá non phía trên vẫn xanh.",
            when=("fruiting", "fed_long",), against=("fed_recent",),
            act="bổ sung phân có kali, chia làm nhiều lần, nhất là khi cây đang nuôi trái; hỏi cán bộ kỹ thuật lượng "
                "bón hợp với tuổi cây.",
        ),
        Reason(
            "Nước tưới bị mặn",
            "Nước nhiễm mặn làm muối đọng lại trong lá, gây cháy chóp và mép lá.",
            "Vườn ở vùng hay bị nước mặn vào mùa khô; nhờ đo độ mặn của nước tưới.",
            when=("norain",), against=("rainy",),
            act="ngưng tưới bằng nguồn nước nghi bị mặn, dùng nước ao trữ hoặc nước mưa; nhờ đo độ mặn trước khi "
                "tưới lại.",
        ),
        Reason(
            "Nấm tấn công",
            "Một số nấm cũng làm lá khô cháy thành mảng, nhất là sau những ngày mưa ẩm.",
            "Vết cháy loang lổ không đều, có viền sẫm màu, lan dần sang lá bên cạnh.",
            when=("rainy", "dense",), against=("norain",),
            act="cắt bỏ lá cháy nặng, đem ra khỏi vườn; tỉa cho tán thoáng; nhờ cán bộ kỹ thuật xem lá trước khi "
                "mua thuốc.",
        ),
    ),
    "anthracnose": (
        Reason(
            "Mưa ẩm kéo dài",
            "Nấm lây theo nước mưa bắn từ lá bệnh sang lá lành, mưa càng dai bệnh càng lan.",
            "Bệnh bùng lên sau các đợt mưa dầm, lá bệnh nhiều nhất ở phần tán rậm.",
            when=("rainy",), against=("norain",),
        ),
        Reason(
            "Thiếu thông thoáng trong tán",
            "Tán rậm làm lá lâu khô sau mưa, nấm có đủ thời gian nảy mầm và ăn vào lá.",
            "Cành đan vào nhau, bên trong tán tối và ẩm.",
            when=("dense",), against=("open",),
        ),
        Reason(
            "Lá, trái bệnh còn trong vườn",
            "Lá và trái bệnh rụng dưới gốc là nơi nấm sống qua mùa rồi lây trở lại.",
            "Dưới gốc còn nhiều lá khô, trái thối chưa dọn.",
            when=(), against=(),
        ),
        Reason(
            "Cây yếu, thiếu dinh dưỡng sau mùa trái",
            "Cây kiệt sức sau thu hoạch mà chưa được bón phục hồi thì lá dễ nhiễm nấm hơn.",
            "Cây vừa thu hoạch xong, lá nhỏ, màu nhạt, đọt ra yếu.",
            when=("postharvest", "fed_long",), against=("fed_recent",),
            act="bón phân phục hồi sau thu hoạch và tỉa bỏ cành già, cành bệnh để cây ra lứa lá mới khỏe.",
        ),
    ),
    "phomopsis_spot": (
        Reason(
            "Cây ra đọt non đúng lúc mưa nhiều",
            "Lá non còn mềm, nước mưa đưa nấm từ lá già lên đọt non.",
            "Đốm xuất hiện nhiều trên lứa lá mới ra trong những tuần mưa.",
            when=("flush", "rainy",), against=("norain",),
        ),
        Reason(
            "Thừa đạm",
            "Bón nhiều đạm làm lá mềm, mỏng, nấm dễ ăn vào.",
            "Lá to, xanh đậm, mềm; gần đây vườn bón nhiều phân đạm.",
            when=("fed_recent",), against=("fed_long",),
        ),
        Reason(
            "Lá bệnh cũ chưa dọn",
            "Nấm sống sẵn trên lá già và lá rụng rồi lây lên lứa lá mới.",
            "Trên lá già và lá rụng dưới gốc có nhiều đốm tương tự.",
            when=(), against=(),
        ),
        Reason(
            "Tưới phun lên tán vào chiều tối",
            "Lá ướt suốt đêm là lúc nấm phát triển.",
            "Vườn đang tưới phun mưa lên tán vào buổi chiều hoặc tối.",
            when=(), against=(),
        ),
    ),
    "rhizoctonia_blight": (
        Reason(
            "Mưa ẩm kéo dài",
            "Nấm từ đất và lá mục leo lên tán khi trời mưa ẩm nhiều ngày.",
            "Bệnh xuất hiện sau đợt mưa dầm, bắt đầu từ các cành thấp.",
            when=("rainy", "soggy",), against=("norain",),
        ),
        Reason(
            "Cành thấp sát mặt đất",
            "Cành lá gần mặt đất dính nước mưa bắn từ đất lên, nấm theo đó vào lá.",
            "Các chùm lá bệnh đầu tiên nằm ở tầng cành thấp nhất.",
            when=(), against=(),
        ),
        Reason(
            "Tán quá dày, lá chạm nhau",
            "Nấm bò từ lá bệnh sang lá lành ở chỗ các lá chạm nhau.",
            "Các lá bệnh dính vào nhau thành chùm, có tơ nấm giăng giữa các lá.",
            when=("dense",), against=("open",),
        ),
        Reason(
            "Lá mục, cỏ rậm dưới gốc",
            "Lá mục ẩm dưới gốc là chỗ nấm sống sẵn.",
            "Dưới gốc có nhiều lá mục, cỏ rậm, đất luôn ẩm.",
            when=(), against=(),
        ),
    ),
    "thrips": (
        Reason(
            "Trời khô nóng, ít mưa",
            "Bọ trĩ sinh sôi rất nhanh khi khô nóng; phải có mưa lớn mới rửa trôi bớt.",
            "Bọ trĩ tăng rõ sau nhiều ngày nắng nóng không mưa.",
            when=("norain", "hot",), against=("rainy",),
        ),
        Reason(
            "Cây ra đọt, ra hoa không đều",
            "Vườn lúc nào cũng có đọt non hoặc hoa thì bọ trĩ luôn có thức ăn và không dứt lứa.",
            "Trong vườn cây thì đang ra đọt, cây thì lá đã già.",
            when=("flush", "flower",), against=(),
        ),
        Reason(
            "Phun mãi một loại thuốc",
            "Dùng lặp một loại thuốc làm bọ trĩ lờn thuốc, phun không còn chết.",
            "Đã phun nhiều lần cùng một thuốc mà bọ trĩ vẫn nhiều.",
            when=("sprayed",), against=(),
        ),
    ),
    "stem_blight": (
        Reason(
            "Vườn ẩm ướt kéo dài",
            "Phần lớn bệnh đốm lá, khô cành lây mạnh khi lá và cành ướt lâu ngày.",
            "Bệnh nặng dần trong mùa mưa, nhẹ lại khi trời khô ráo.",
            when=("rainy", "soggy",), against=("norain",),
        ),
        Reason(
            "Vết cắt tỉa không được giữ sạch",
            "Kéo, cưa dùng từ cây bệnh sang cây lành đưa mầm bệnh vào vết cắt.",
            "Cành khô bắt đầu từ chỗ vết cắt cũ hoặc chỗ cành bị gãy, trầy.",
            when=(), against=(),
        ),
        Reason(
            "Cây yếu, thiếu chăm sóc",
            "Cây thiếu phân, thiếu nước hoặc rễ yếu thì cành dễ bị bệnh tấn công và khô dần.",
            "Cây bị bệnh là những cây còi, lá thưa hơn các cây xung quanh.",
            when=("fed_long", "drysoil",), against=("fed_recent",),
            act="tưới đủ nước và bón phân cân đối để cây khỏe lại, ra cành mới thay cành khô.",
        ),
    ),
    "canker": (
        Reason(
            "Mưa nhiều, lá ướt lâu",
            "Mầm bệnh lây theo nước mưa bắn và ăn vào lá khi lá ướt lâu.",
            "Đốm mới xuất hiện nhiều sau những ngày mưa.",
            when=("rainy",), against=("norain",),
        ),
        Reason(
            "Thiếu thông thoáng trong tán",
            "Trong tán rậm lá khó khô, bệnh lây từ lá này sang lá khác.",
            "Lá bệnh tập trung ở phía trong tán, chỗ khuất nắng.",
            when=("dense",), against=("open",),
        ),
        Reason(
            "Tưới phun lên tán vào chiều tối",
            "Lá ướt suốt đêm tạo điều kiện cho bệnh.",
            "Vườn đang tưới phun mưa lên tán vào buổi chiều hoặc tối.",
            when=(), against=(),
        ),
    ),
    "pink_disease": (
        Reason(
            "Mùa mưa, cành ẩm lâu ngày",
            "Nấm hồng phát tán và bám vào cành khi trời ẩm ướt kéo dài.",
            "Bệnh xuất hiện trong mùa mưa, ở chỗ chảng ba cành hay đọng nước.",
            when=("rainy",), against=("norain",),
        ),
        Reason(
            "Thiếu nắng trong tán",
            "Cành nằm sâu trong tán rậm ít nắng, vỏ cành ẩm nên nấm dễ mọc.",
            "Cành bệnh nằm phía trong tán, bị các cành khác che kín.",
            when=("dense",), against=("open",),
        ),
        Reason(
            "Cành bệnh cũ chưa cắt bỏ",
            "Cành bệnh để lại trên cây là nguồn lây sang cành khác.",
            "Trên cây còn cành khô, vỏ nứt, có mảng hồng từ mùa trước.",
            when=(), against=(),
        ),
    ),
    "gummosis": (
        Reason(
            "Đất úng, thiếu thoát nước",
            "Nấm trong đất phát triển mạnh khi đất sũng nước, rồi ăn vào rễ, cổ rễ và thân.",
            "Sau mưa nước đọng quanh gốc lâu rút; vết chảy nhựa thường nằm gần gốc.",
            when=("soggy", "rainy",), against=("drysoil",),
        ),
        Reason(
            "Thân bị trầy xước",
            "Vết thương do cắt cỏ, va quẹt, cắt tỉa là cửa cho nấm vào thân.",
            "Vết nứt, chảy nhựa bắt đầu từ chỗ thân từng bị trầy, bị cắt.",
            when=(), against=(),
        ),
        Reason(
            "Gốc bị che kín, thiếu thông thoáng",
            "Cỏ, lá, rác phủ sát gốc giữ ẩm quanh thân suốt ngày.",
            "Quanh gốc cỏ mọc cao, hoặc rơm rác tủ sát thân cây.",
            when=(), against=(),
        ),
    ),
    "mealybug": (
        Reason(
            "Trời khô nóng",
            "Rệp sáp sinh sôi nhanh khi khô nóng, ít mưa.",
            "Rệp tăng rõ trong những tuần nắng nóng không mưa.",
            when=("norain", "hot",), against=("rainy",),
        ),
        Reason(
            "Kiến tha và bảo vệ rệp",
            "Kiến ăn chất ngọt rệp tiết ra, nên tha rệp đi khắp cây và đuổi các loài ăn rệp.",
            "Có nhiều kiến bò lên xuống thân, cành, quanh các cụm rệp.",
            when=("ants",), against=("no_ants",),
        ),
        Reason(
            "Tán rậm, nhiều chỗ khuất",
            "Rệp trú ở khe gai trái, kẽ cành khuất nắng, nơi nước và thuốc khó tới.",
            "Rệp tập trung ở chùm trái và cành nằm sâu trong tán.",
            when=("dense",), against=("open",),
        ),
    ),
    "fruit_rot": (
        Reason(
            "Mưa nhiều, vườn ẩm",
            "Nấm theo nước mưa bắn từ đất lên trái và lây từ trái này sang trái khác.",
            "Trái thối xuất hiện sau các đợt mưa lớn.",
            when=("rainy",), against=("norain",),
        ),
        Reason(
            "Thiếu thoát nước",
            "Vườn đọng nước làm nấm trong đất sinh sôi mạnh.",
            "Mương, rãnh cạn hoặc bị lấp; nước mưa rút chậm.",
            when=("soggy",), against=("drysoil",),
        ),
        Reason(
            "Trái nằm thấp, gần mặt đất",
            "Trái càng gần đất càng dễ dính nước bắn mang nấm.",
            "Những trái bệnh đầu tiên là trái ở cành thấp.",
            when=(), against=(),
        ),
        Reason(
            "Trái bệnh chưa được dọn",
            "Trái thối để trên cây hoặc dưới gốc là ổ nấm lây cho cả vườn.",
            "Dưới gốc còn trái thối, trên cây còn trái có vết đen.",
            when=(), against=(),
        ),
    ),
    "sooty_mold": (
        Reason(
            "Trên cây đang có rệp sáp hoặc rầy",
            "Rệp, rầy thải ra chất ngọt; nấm đen mọc trên chất ngọt đó.",
            "Lật mặt dưới lá, xem kẽ cành, cuống trái: có rệp trắng hoặc rầy.",
            when=(), against=(),
        ),
        Reason(
            "Có nhiều kiến",
            "Kiến nuôi rệp để lấy chất ngọt nên rệp ngày càng nhiều.",
            "Kiến bò thành hàng trên thân và cành.",
            when=("ants",), against=("no_ants",),
        ),
        Reason(
            "Trời khô nóng",
            "Rệp, rầy sinh sôi mạnh khi khô nóng, kéo theo bồ hóng.",
            "Bồ hóng dày lên trong những tuần nắng nóng, ít mưa.",
            when=("norain", "hot",), against=("rainy",),
        ),
    ),
    "yellow_leaf": (
        Reason(
            "Rễ thối, ngạt vì đất úng",
            "Rễ ngâm nước lâu bị thối, cây không hút được nước và phân nên lá vàng rồi rụng.",
            "Bới nhẹ đất quanh gốc: rễ tơ nâu đen, dễ tuột vỏ, đất có mùi hôi.",
            when=("soggy", "rainy",), against=("drysoil",),
        ),
        Reason(
            "Thiếu đạm",
            "Thiếu đạm thì lá già vàng đều cả lá trước, cây chậm lớn.",
            "Lá già phía dưới vàng đều, lá non nhỏ, đọt ra ngắn; đã lâu chưa bón phân.",
            when=("fed_long",), against=("fed_recent",),
            act="khi đã chắc rễ còn khỏe, bón bổ sung phân có đạm, chia nhỏ nhiều lần; lá non ra sau sẽ xanh trở lại.",
        ),
        Reason(
            "Thiếu ma-giê",
            "Thiếu ma-giê thì phần thịt lá giữa các gân vàng đi, còn gân lá vẫn xanh.",
            "Lá già vàng loang giữa các gân như hình xương cá, gân chính vẫn xanh.",
            when=("fed_long",), against=(),
            act="khi đã chắc rễ còn khỏe, bổ sung phân có ma-giê (bón gốc hoặc phun lên lá); hỏi cán bộ kỹ thuật "
                "lượng dùng.",
        ),
        Reason(
            "Thiếu sắt, kẽm",
            "Thiếu các chất này thì lá non vàng nhạt và nhỏ lại; hay gặp ở đất bón nhiều vôi.",
            "Lá non trên ngọn vàng nhạt nhưng gân còn xanh, lá nhỏ và hẹp hơn bình thường.",
            when=(), against=(),
            act="phun phân bón lá có sắt, kẽm vào các đợt đọt non; chưa bón thêm vôi khi chưa đo độ chua của đất.",
        ),
    ),
    "psyllid": (
        Reason(
            "Cây ra đọt lai rai, không đều",
            "Đọt non là chỗ rầy đẻ trứng và chích hút. Vườn lúc nào cũng có đọt non thì rầy nối lứa liên tục.",
            "Trong vườn cây thì đang ra đọt, cây thì lá đã già; trên một cây có đọt ra nhiều đợt khác nhau.",
            when=("flush",), against=(),
        ),
        Reason(
            "Phun thuốc làm chết thiên địch",
            "Phun thuốc trừ sâu nhiều lần làm chết bọ rùa, ong ký sinh vốn ăn rầy, nên rầy bùng lên lại nhanh hơn.",
            "Đã phun thuốc nhiều lần mà rầy vẫn nhiều; trong vườn ít thấy bọ rùa.",
            when=("sprayed",), against=(),
        ),
        Reason(
            "Bón nhiều phân đạm",
            "Đạm nhiều làm cây ra đọt non mềm và liên tục, rầy có sẵn thức ăn.",
            "Mới bón nhiều phân đạm; đọt ra dày, lá non mềm và xanh đậm.",
            when=("fed_recent",), against=("fed_long",),
            act="bón phân cân đối, chia đạm thành nhiều lần nhỏ để cây ra đọt gọn từng đợt.",
        ),
    ),
}

# ----------------------------------------------------------------------------------------------------------------
# Câu hỏi cho người trồng. Mỗi câu trả lời cho một "dữ kiện"; dữ kiện dùng để xếp các lý do ở trên.
# ----------------------------------------------------------------------------------------------------------------
QUESTIONS: tuple[dict, ...] = (
    {"key": "rain", "text": "Mấy ngày qua có mưa không?",
     "options": (("none", "Không mưa"), ("little", "Mưa ít"), ("much", "Mưa nhiều"))},
    {"key": "sun", "text": "Nắng có gắt không?",
     "options": (("harsh", "Nắng gắt"), ("mild", "Nắng vừa, râm mát"))},
    {"key": "soil", "text": "Đất quanh gốc bây giờ thế nào?",
     "options": (("dry", "Khô, nứt"), ("ok", "Ẩm vừa"), ("soggy", "Sũng nước, đọng nước"))},
    {"key": "feed", "text": "Lần bón phân gần nhất cách đây bao lâu?",
     "options": (("recent", "Trong 2 tuần qua"), ("normal", "1 - 3 tháng"), ("long", "Hơn 3 tháng"))},
    {"key": "spray", "text": "Trong 2 tuần qua có phun thuốc không?",
     "options": (("yes", "Có"), ("no", "Không"))},
    {"key": "canopy", "text": "Tán cây rậm hay thoáng?",
     "options": (("dense", "Rậm, bên trong tối và ẩm"), ("open", "Thoáng, nắng lọt vào được"))},
    {"key": "stage", "text": "Cây đang ở giai đoạn nào?",
     "options": (("flush", "Ra đọt non"), ("flower", "Ra hoa, trái non"), ("fruit", "Đang nuôi trái"),
                 ("after", "Vừa thu hoạch xong"))},
    {"key": "ants", "text": "Trên cây có nhiều kiến không?",
     "options": (("yes", "Có nhiều kiến"), ("no", "Không thấy"))},
)
ANSWER_VALUES = {question["key"]: {value for value, _ in question["options"]} for question in QUESTIONS}

# (câu hỏi, câu trả lời) -> (dữ kiện, cách nói lại dữ kiện đó)
ANSWER_FACTS: dict[tuple[str, str], tuple[str, str]] = {
    ("rain", "none"): ("norain", "mấy ngày qua không mưa"),
    ("rain", "much"): ("rainy", "mấy ngày qua mưa nhiều"),
    ("sun", "harsh"): ("hot", "nắng gắt"),
    ("soil", "dry"): ("drysoil", "đất quanh gốc khô"),
    ("soil", "ok"): ("moist", "đất quanh gốc ẩm vừa"),
    ("soil", "soggy"): ("soggy", "đất quanh gốc sũng nước"),
    ("feed", "recent"): ("fed_recent", "mới bón phân trong 2 tuần qua"),
    ("feed", "long"): ("fed_long", "hơn 3 tháng chưa bón phân"),
    ("spray", "yes"): ("sprayed", "mới phun thuốc trong 2 tuần qua"),
    ("canopy", "dense"): ("dense", "tán cây rậm"),
    ("canopy", "open"): ("open", "tán cây thoáng"),
    ("stage", "flush"): ("flush", "cây đang ra đọt non"),
    ("stage", "flower"): ("flower", "cây đang ra hoa, trái non"),
    ("stage", "fruit"): ("fruiting", "cây đang nuôi trái"),
    ("stage", "after"): ("postharvest", "cây vừa thu hoạch xong"),
    ("ants", "yes"): ("ants", "trên cây có nhiều kiến"),
    ("ants", "no"): ("no_ants", "không thấy kiến trên cây"),
}
FIT_FROM = 0.5      # chỉ số thời tiết vùng (0 - 1) từ mức này mới được tính là một dữ kiện
REASONS_NOTE = ("Ảnh cho biết cây đang bị gì. Còn vì sao bị thì phải đối chiếu thêm ngoài vườn; có thể cùng lúc có hơn "
                "một lý do.")
ASK_MORE = "Bà con trả lời vài câu hỏi về mưa, nắng, đất, phân bón để công cụ chỉ ra lý do hợp nhất."


def clean_answers(answers: dict | None) -> dict[str, str]:
    """Chỉ giữ các câu trả lời hợp lệ."""
    if not isinstance(answers, dict):
        return {}
    return {key: value for key, value in answers.items() if value in ANSWER_VALUES.get(key, ())}


def gather_facts(answers: dict | None, weather_numbers: dict | None) -> dict[str, tuple[str, str]]:
    """Dữ kiện -> (cách nói, nguồn). Nguồn là ``"answer"`` (bà con cho biết) hoặc ``"weather"`` (thời tiết vùng).

    Điều bà con tự thấy ở vườn được ưu tiên; thời tiết vùng chỉ bù cho câu chưa được trả lời.
    """
    answers = clean_answers(answers)
    facts = {}
    for item in answers.items():
        if item in ANSWER_FACTS:
            fact, words = ANSWER_FACTS[item]
            facts[fact] = (words, "answer")
    if weather_numbers:
        if "rain" not in answers:
            if weather_numbers["wetness"] >= FIT_FROM:
                facts["rainy"] = ("mấy ngày qua ẩm ướt, hay mưa", "weather")
            elif weather_numbers["dryness"] >= FIT_FROM:
                facts["norain"] = ("mấy ngày qua khô, ít mưa", "weather")
        if "sun" not in answers and weather_numbers["dryness"] >= FIT_FROM and weather_numbers["temp_max"] >= HOT_FROM:
            facts["hot"] = ("nắng nóng", "weather")
        if "soil" not in answers and weather_numbers["waterlogging"] >= FIT_FROM:
            facts["soggy"] = ("mấy ngày qua mưa lớn, đất dễ úng", "weather")
    return facts


def facts_used(facts: dict[str, tuple[str, str]]) -> list[dict]:
    """Danh sách dữ kiện để hiển thị: nói gì, ai nói."""
    source = {"answer": "Bà con cho biết", "weather": "Thời tiết vùng"}
    return [{"text": words[0].upper() + words[1:], "source": source[origin]} for words, origin in facts.values()]


def _because(pairs: list[tuple[str, str]]) -> str:
    said = [words for words, origin in pairs if origin == "answer"]
    seen = [words for words, origin in pairs if origin == "weather"]
    parts = []
    if said:
        parts.append("điều bà con cho biết (" + ", ".join(said) + ")")
    if seen:
        parts.append("thời tiết vùng (" + ", ".join(seen) + ")")
    return " và ".join(parts)


def reasons(key: str, facts: dict[str, tuple[str, str]] | None = None) -> list[dict]:
    """Các lý do thường gặp của một tình trạng, xếp theo dữ kiện: hợp nhất lên đầu, ít khả năng xuống cuối."""
    facts = facts or {}
    items = []
    for reason in REASONS[key]:
        support = [facts[fact] for fact in reason.when if fact in facts]
        contra = [facts[fact] for fact in reason.against if fact in facts]
        likely, unlikely = bool(support) and not contra, bool(contra) and not support
        note = ""
        if likely:
            note = f"Hợp với {_because(support)}."
        elif unlikely:
            note = f"Ít khả năng, vì không hợp với {_because(contra)}."
        elif support and contra:
            note = f"Có điểm hợp với {_because(support)}, nhưng không hợp với {_because(contra)}."
        items.append({
            "title": reason.title, "text": reason.text, "check": reason.check, "act": reason.act, "likely": likely,
            "unlikely": unlikely, "likely_text": note, "_rank": (0, -len(support)) if likely else (2, 0) if unlikely else (1, 0),
        })
    items.sort(key=lambda item: item.pop("_rank"))
    return items


def reason_actions(ranked: list[dict], limit: int = 2) -> list[str]:
    """Việc riêng của các lý do hợp với dữ kiện, để nối vào cuối "Nên làm gì".

    Chỉ lấy lý do được dữ kiện ủng hộ và không bị dữ kiện nào phản bác (``likely``), tối đa ``limit`` lý do, giữ thứ tự
    xếp hạng. Câu luôn mở bằng "Nếu đúng là ..." vì ảnh và vài câu trả lời chưa đủ để khẳng định nguyên nhân.
    """
    out = []
    for item in ranked:
        if item["likely"] and item.get("act"):
            out.append(f"Nếu đúng là {item['title'][0].lower() + item['title'][1:]}: {item['act']}")
        if len(out) == limit:
            break
    return out


def analysis_text(key: str, ranked: list[dict], facts: dict) -> str:
    """Một câu tóm tắt phần phân tích vì sao."""
    if not ranked:
        return ""
    likely = [item["title"][0].lower() + item["title"][1:] for item in ranked if item["likely"]]
    if likely:
        return "Theo các dữ kiện đang có, lý do hợp nhất là: " + "; ".join(likely[:2]) + "."
    if facts:
        return "Các dữ kiện đang có chưa chỉ rõ lý do nào. Hãy đối chiếu từng lý do dưới đây ngoài vườn."
    return ASK_MORE


HARM = ("Không hại", "Hại nhẹ", "Hại vừa", "Hại nặng")
HARM_TEXT = (
    "Cây đang khỏe.",
    "Bệnh nhẹ: ít ảnh hưởng đến năng suất nếu xử lý đúng lúc.",
    "Bệnh vừa: làm cây yếu và giảm năng suất nếu để lâu.",
    "Bệnh nặng: lây nhanh hoặc làm chết cành, mất trái.",
)

# Mức gấp: nhãn ngắn và câu đầy đủ. Số 1 - 4 và 0 là mức do ``env.risk.advise`` tính.
URGENCY = {
    1: ("Làm ngay", "Nên xử lý trong 1 - 2 ngày tới."),
    2: ("Làm trong tuần", "Nên xử lý trong tuần này."),
    3: ("Theo dõi thêm", "Chưa gấp. Theo dõi thêm và xử lý trong đợt chăm sóc vườn sắp tới."),
    4: ("Chưa cần làm gì", "Chưa cần làm gì. Cứ thăm vườn đều đặn."),
    0: ("Cần xem lại", "Chưa nên phun xịt gì theo kết quả này. Hãy chụp lại ảnh rõ hơn hoặc nhờ cán bộ kỹ thuật xem."),
}

RETAKE = (
    "Chụp một lá (hoặc một trái, một đoạn cành) nằm gọn giữa khung hình.",
    "Chụp ở chỗ đủ sáng, không ngược nắng, giữ chắc tay cho ảnh nét.",
    "Chụp gần vừa phải để thấy rõ vết bệnh.",
    "Nếu chụp lại vẫn chưa chắc, mang mẫu đến cán bộ kỹ thuật hoặc trạm bảo vệ thực vật.",
)

# Ảnh không có cây: nói thẳng, không gọi tên bệnh, chỉ cách chụp ảnh dùng được.
STRANGE_NAME = "Không nhận ra cây trong ảnh"
STRANGE_SHORT = "Chưa xem được"
STRANGE_TEXT = ("Ảnh này không giống ảnh chụp cây nên công cụ không gọi tên bệnh. Công cụ chỉ xem được lá, trái, cành và "
                "thân cây sầu riêng.")
STRANGE_URGENCY = "Chưa có gì để xử lý. Hãy chụp lại lá, trái, cành hoặc thân cây sầu riêng."
STRANGE_ACTIONS = (
    "Chụp một lá, một trái, một đoạn cành hoặc một khúc thân cây sầu riêng, nằm gọn giữa khung hình.",
    "Đứng gần để cây chiếm gần hết ảnh, đừng để người, đồ vật hay nền chiếm phần lớn.",
    "Chụp ở chỗ đủ sáng, không ngược nắng, giữ chắc tay cho ảnh nét.",
    "Nếu đúng là ảnh sầu riêng, bấm “Đúng là sầu riêng, vẫn xem” rồi đối chiếu kỹ dấu hiệu trên cây.",
)
HOT_FROM = 33.0             # °C: từ mức này mới nói "nắng nóng"
RAINY_WEEK_MM = 50.0        # mm / 7 ngày: từ mức này mới nói "mưa nhiều"
SOGGY_FROM = 0.5            # chỉ số đất úng: từ mức này mới nói "đất dễ úng"


def _dry_words(numbers: dict) -> str:
    return "khô, ít mưa, nắng nóng" if numbers["temp_max"] >= HOT_FROM else "khô, ít mưa"


def driver_words(driver: str, numbers: dict) -> str:
    """Yếu tố thời tiết (chuỗi ``driver`` của ``env.risk.pressure``) nói bằng lời thường, đúng với số đo thật."""
    if driver == "ẩm ướt trên tán":
        return "ẩm ướt, lá lâu khô"
    if driver == "mưa nhiều, đất úng":
        return "mưa nhiều, đất dễ úng" if numbers["waterlogging"] >= SOGGY_FROM else "ẩm ướt kéo dài"
    if driver == "đất úng sau mưa lớn":
        return "mưa lớn, đất dễ úng"
    if driver in ("khô, nóng, ít mưa", "nắng nóng, khô hanh"):
        return _dry_words(numbers)
    return driver
LEVEL_TEXT = {"cao": "Dễ bùng phát", "trung bình": "Cần để ý", "thấp": "Ít lo"}
# Bệnh lây thì "lan"; sâu hại thì "sinh sôi"; tình trạng do rễ, do chăm sóc thì "nặng thêm".
SPREAD = {
    "thrips": ("sinh sôi mạnh", "có thể tăng thêm"),
    "mealybug": ("sinh sôi mạnh", "có thể tăng thêm"),
    "psyllid": ("sinh sôi mạnh", "có thể tăng thêm"),
    "sooty_mold": ("dày thêm", "có thể dày thêm"),
    "leaf_blight": ("nặng thêm", "có thể nặng thêm"),
    "yellow_leaf": ("nặng thêm", "có thể nặng thêm"),
    "gummosis": ("nặng thêm", "có thể nặng thêm"),
}
NO_REGION = "Chưa biết thời tiết: bà con chưa trả lời câu hỏi về mưa và chưa chọn vùng trồng."


def number(value: float, digits: int = 0) -> str:
    """Số viết kiểu Việt Nam: dấu phẩy thập phân, bỏ ``,0`` thừa."""
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text.replace(".", ",")


def percent(value: float, digits: int = 0) -> str:
    return number(value * 100, digits) + "%"


def per_hundred(value: float) -> int:
    """Số ảnh trên 100, làm tròn xuống để không nói quá."""
    return int(math.floor(value * 100 + 1e-9))


def name(key: str) -> str:
    return PLAIN[key].name


def lower_name(key: str) -> str:
    text = PLAIN[key].name
    return text[0].lower() + text[1:]


def class_payload(key: str, facts: dict[str, tuple[str, str]] | None = None) -> dict:
    item, severity = PLAIN[key], CLASS_INFO[key].severity
    ranked = reasons(key, facts)
    return {
        "key": key, "name_vi": item.name, "group": item.group, "part": item.part, "severity": severity,
        "harm": HARM[severity], "harm_text": HARM_TEXT[severity], "cause": item.cause, "signs": item.signs,
        "reasons": ranked, "reasons_note": REASONS_NOTE if ranked else "",
        "analysis_text": analysis_text(key, ranked, facts or {}), "actions": list(item.actions),
    }


def certainty(
    top_key: str, second_key: str, probability: float, threshold: float, quality_ok: bool,
    selective_accuracy: float | None = None, doubted: bool = False,
) -> tuple[str, str]:
    """Nhãn ngắn và câu nói về độ chắc của kết quả. ``doubted``: ảnh không giống ảnh cây, xem theo lời người gửi."""
    if doubted:
        return ("Chỉ để tham khảo",
                "Bà con nói đây đúng là sầu riêng nên công cụ vẫn xem, nhưng ảnh không giống ảnh cây. Tên bệnh ở đây chỉ để "
                "tham khảo; hãy đối chiếu kỹ dấu hiệu trên cây hoặc chụp lại gần hơn.")
    if not quality_ok:
        return ("Ảnh chưa đủ rõ",
                "Ảnh chưa đủ rõ nên công cụ chưa dám kết luận. Tên bệnh ở đây chỉ để tham khảo; hãy chụp lại ảnh rõ hơn.")
    if probability < threshold:
        return ("Chưa chắc",
                f"Chưa chắc. Ảnh này giống {lower_name(top_key)} nhất, nhưng cũng có nét của {lower_name(second_key)}. "
                "Hãy chụp lại rõ hơn hoặc nhờ cán bộ kỹ thuật xem.")
    text = "Khá chắc."
    if selective_accuracy:
        text += (f" Khi kiểm tra, với những ảnh công cụ chắc cỡ này thì cứ 100 ảnh đúng khoảng "
                 f"{per_hundred(selective_accuracy)} ảnh.")
    return "Khá chắc", text


def pressure_payload(item: dict, numbers: dict, forecast: bool = False) -> dict:
    """Mức thời tiết thuận cho một bệnh, nói bằng lời thường.

    ``item`` là ``DiseasePressure.as_dict()``, ``numbers`` là ``WeatherSummary.as_dict()`` của cùng cửa sổ thời tiết.
    ``forecast``: cửa sổ là dự báo những ngày tới, nên câu nói về "mấy ngày tới" thay vì "mấy ngày qua".
    """
    key, level = item["key"], item["level"]
    driver = driver_words(item["driver"], numbers)
    high, medium = SPREAD.get(key, ("lan nhanh", "có thể lan thêm"))
    span = "mấy ngày tới" if forecast else "mấy ngày qua"
    if level == "cao":
        text = f"{span[0].upper() + span[1:]} trời {driver} nên {lower_name(key)} dễ {high}."
    elif level == "trung bình":
        text = f"{span[0].upper() + span[1:]} trời {driver}, {lower_name(key)} {medium}."
    else:
        text = f"Thời tiết {span} chưa thuận cho {lower_name(key)}."
    return {
        "key": key, "name_vi": name(key), "score": item["score"], "level": level, "level_text": LEVEL_TEXT[level],
        "text": text,
    }


def _listing(names: list[str], limit: int = 4) -> str:
    shown = names[:limit]
    rest = len(names) - len(shown)
    text = "; ".join(shown)                     # có tên bệnh chứa dấu phẩy
    return f"{text} và {rest} tình trạng khác" if rest > 0 else text


def weather_words(summary: dict, pressures: list[dict], forecast: bool = False) -> dict:
    """Câu tóm tắt thời tiết của vùng và vài con số dễ hiểu. ``pressures`` đã qua ``pressure_payload``."""
    span = f"{summary['days']} ngày tới" if forecast else f"{summary['days']} ngày qua"
    if summary["wetness"] >= 0.55:
        rainy = summary["rain_total"] >= RAINY_WEEK_MM * summary["days"] / 7.0
        sky = "trời mưa nhiều, ẩm ướt" if rainy else "trời ẩm ướt, hay có mưa"
    elif summary["dryness"] >= 0.55:
        sky = "trời " + _dry_words(summary)
    else:
        sky = "thời tiết khá ôn hòa"
    head = f"Dự báo {span} {sky}" if forecast else f"{span[0].upper() + span[1:]} {sky}"
    high = [item["name_vi"].lower() for item in pressures if item["level"] == "cao"]
    medium = [item["name_vi"].lower() for item in pressures if item["level"] == "trung bình"]
    if high:
        tail = f"Dễ bùng phát: {_listing(high)}. Nên thăm vườn kỹ hơn."
    elif medium:
        tail = f"Cần để ý: {_listing(medium)}."
    else:
        tail = "Chưa thuận cho bệnh nào rõ rệt."
    return {
        "headline": sky[0].upper() + sky[1:],
        "text": f"{head}. {tail}",
        "facts": [
            {"label": "Số ngày có mưa", "value": f"{summary['rain_days']} trong {summary['days']} ngày"},
            {"label": "Tổng lượng mưa", "value": f"{number(summary['rain_total'])} mm"},
            {"label": "Nóng nhất", "value": f"{number(summary['temp_max'])} độ"},
            {"label": "Độ ẩm không khí", "value": f"{number(summary['humidity_mean'])}%"},
        ],
    }


def advice_payload(
    raw: dict, key: str, numbers: dict | None, watch: dict | None = None, weather_source: str = ""
) -> dict:
    """Khuyến nghị cho người trồng. ``raw`` là kết quả của ``env.risk.advise`` (giữ nguyên mức ưu tiên).

    ``numbers``: ``WeatherSummary.as_dict()`` hoặc ``None`` khi chưa có thời tiết.
    ``watch``: với lá khỏe, bệnh đang được thời tiết ủng hộ nhất (đã qua ``pressure_payload``), nếu có.
    """
    priority = raw["priority"]
    label, urgency = URGENCY[priority]
    has_weather = numbers is not None
    pressure = pressure_payload(raw["pressure"], numbers) if raw.get("pressure") and has_weather else None
    if priority == 0:
        weather_text = "Chưa xét thời tiết, vì kết quả xem ảnh chưa chắc." if has_weather else NO_REGION
        why = ["Công cụ chưa đủ chắc về kết quả này nên chưa khuyên xử lý."]
        actions = list(RETAKE)
    elif key == "healthy":
        why = ["Không thấy dấu hiệu bệnh trên ảnh."]
        if not has_weather:
            weather_text = NO_REGION
        elif watch and watch["level"] == "cao":
            weather_text = watch["text"]
            why.append("Thời tiết đang dễ sinh bệnh nên cần thăm vườn dày hơn.")
            urgency = "Lá đang khỏe. Thời tiết đang dễ sinh bệnh, nên thăm vườn dày hơn, 2 - 3 ngày một lần."
        else:
            weather_text = "Thời tiết mấy ngày qua chưa thuận cho bệnh nào rõ rệt."
        actions = list(PLAIN[key].actions)
    else:
        why = [HARM_TEXT[CLASS_INFO[key].severity]]
        if pressure:
            weather_text = pressure["text"]
            why.append(weather_text)
        else:
            weather_text = NO_REGION
            why.append("Chưa biết thời tiết, nên mức gấp mới chỉ dựa vào loại bệnh.")
        actions = list(PLAIN[key].actions)
    return {
        "priority": priority, "label": label, "urgency_text": urgency, "weather_text": weather_text,
        "weather_source": weather_source if has_weather else "", "why": why, "actions": actions, "pressure": pressure,
    }


PHOTO_CRITERION = "Ảnh phải chụp cây, đủ lớn, đủ nét và đủ sáng thì mới thấy rõ vết bệnh."


def strange_trace(threshold: float) -> list[dict]:
    """Năm bước khi trong ảnh không có cây: dừng ở bước 1, bốn bước sau nói rõ là chưa xét."""
    skipped = "Chưa xét, vì không nhận ra cây trong ảnh."
    return [
        {"step": 1, "title": "Ảnh có đủ rõ không?", "ok": False,
         "result": "Không nhận ra lá, trái, cành hay thân cây trong ảnh.", "criterion": PHOTO_CRITERION},
        {"step": 2, "title": "Cây đang bị gì?", "ok": False, "result": skipped,
         "criterion": "Công cụ chỉ gọi tên bệnh khi trong ảnh có cây. Gọi tên bệnh cho một tấm ảnh lạ là nói liều."},
        {"step": 3, "title": "Kết quả có chắc không?", "ok": False, "result": skipped,
         "criterion": f"Chỉ kết luận khi độ chắc từ {percent(threshold)} trở lên."},
        {"step": 4, "title": "Vì sao cây bị?", "ok": False, "result": skipped,
         "criterion": "So các lý do thường gặp của bệnh với điều bà con cho biết và thời tiết 7 ngày qua của vùng."},
        {"step": 5, "title": "Nên làm gì, gấp không?", "ok": False, "result": STRANGE_URGENCY,
         "criterion": "Kết quả chưa chắc thì chưa xử lý."},
    ]


def trace(
    *, quality_ok: bool, failed: list[str], top_key: str, probability: float, threshold: float, passes: bool,
    confident: bool, n_classes: int, has_facts: bool, analysis: str, advice: dict, doubted: bool = False,
) -> list[dict]:
    """Năm bước của một lần chẩn đoán: câu hỏi, câu trả lời và tiêu chí, đều bằng lời thường."""
    if not confident:
        why = "Chưa phân tích, vì kết quả xem ảnh chưa chắc."
    elif top_key == "healthy":
        why = "Lá đang khỏe nên không cần tìm lý do."
    else:
        why = analysis
    urgency = advice["urgency_text"]
    if advice.get("pressure") and confident:
        urgency += " " + advice["weather_text"]
    return [
        {
            "step": 1, "title": "Ảnh có đủ rõ không?", "ok": quality_ok and not doubted,
            "result": ("Công cụ không nhận ra cây trong ảnh, xem tiếp theo lời bà con." if doubted
                       else "Ảnh đủ rõ để xem." if quality_ok else "Chưa đạt: " + ", ".join(failed) + "."),
            "criterion": PHOTO_CRITERION,
        },
        {
            "step": 2, "title": "Cây đang bị gì?", "ok": True,
            "result": f"Giống nhất: {lower_name(top_key)}.",
            "criterion": f"Công cụ so ảnh với {n_classes} tình trạng đã học và chọn tình trạng giống nhất.",
        },
        {
            "step": 3, "title": "Kết quả có chắc không?", "ok": passes and not doubted,
            "result": ("Không tính độ chắc, vì ảnh không giống ảnh cây." if doubted
                       else f"Khá chắc ({percent(probability, 1)})." if passes
                       else f"Chưa chắc ({percent(probability, 1)}, cần từ {percent(threshold)})."),
            "criterion": f"Chỉ kết luận khi độ chắc từ {percent(threshold)} trở lên. Thấp hơn thì công cụ đề nghị "
                         "chụp lại hoặc hỏi cán bộ kỹ thuật, không đoán liều.",
        },
        {
            "step": 4, "title": "Vì sao cây bị?", "ok": bool(confident and (has_facts or top_key == "healthy")),
            "result": why,
            "criterion": "So các lý do thường gặp của bệnh này với điều bà con cho biết (mưa, nắng, đất, phân bón, "
                         "tán cây) và thời tiết 7 ngày qua của vùng. Điều bà con tự thấy ở vườn được ưu tiên hơn "
                         "số liệu của vùng.",
        },
        {
            "step": 5, "title": "Nên làm gì, gấp không?", "ok": confident,
            "result": urgency,
            "criterion": "Bệnh càng nặng và thời tiết càng thuận cho bệnh thì càng phải làm sớm. Thời tiết chỉ dùng "
                         "để xếp việc gấp hay chưa, không làm đổi kết quả xem ảnh. Kết quả chưa chắc thì chưa xử lý.",
        },
    ]


def questions() -> list[dict]:
    """Các câu hỏi cho người trồng, ở dạng giao diện dùng được ngay."""
    return [
        {"key": q["key"], "text": q["text"], "options": [{"value": v, "label": label} for v, label in q["options"]]}
        for q in QUESTIONS
    ]


def trust(headline: dict) -> dict | None:
    """Công cụ đúng đến đâu, nói bằng số ảnh trên 100. ``None`` nếu thẻ mô hình chưa có số liệu."""
    needed = ("n_test", "test_accuracy", "coverage", "selective_accuracy")
    if any(headline.get(field) is None for field in needed):
        return None
    correct, sure, sure_correct = (per_hundred(headline[f]) for f in needed[1:])
    return {
        "note": f"Kiểm tra trên {headline['n_test']:,} ảnh mà công cụ chưa từng thấy lúc học.".replace(",", "."),
        "correct_per_100": correct,
        "items": [
            {"value": f"{correct} / 100", "text": "ảnh được gọi đúng tên bệnh."},
            {"value": f"{sure} / 100", "text": "ảnh công cụ đủ chắc để tự kết luận. Số còn lại công cụ đề nghị chụp lại "
                                               "hoặc hỏi cán bộ kỹ thuật."},
            {"value": f"{sure_correct} / 100", "text": "ảnh đúng, tính riêng những ảnh công cụ đã tự kết luận."},
        ],
    }


def limits(n_classes: int, scope: dict | None = None) -> list[str]:
    strange = []
    if scope:
        tested = scope["tested"]["everyday_photos"]
        strange.append(
            f"Ảnh người, đồ vật, con vật thì công cụ nói thẳng là không nhận ra cây. Thử 1.000 ảnh như vậy, còn khoảng "
            f"{round(tested['named_after'] * 1000)} ảnh bị gọi nhầm tên bệnh. Lá của cây khác thì công cụ chưa phân biệt "
            "được, nên hãy chụp đúng cây sầu riêng.")
    return strange + [
        f"Công cụ chỉ biết {n_classes} tình trạng trong danh sách. Gặp bệnh khác, công cụ vẫn sẽ gọi bằng một tên "
        "trong danh sách, nên hãy đối chiếu dấu hiệu trên cây.",
        "Công cụ đã học ảnh từ bốn nguồn: lá chụp cận trên cây, ảnh chụp ngoài vườn, lá trên cây chụp xa và lá hái đặt "
        "trên giấy. Ảnh chụp kiểu khác hẳn (cả cây từ xa, ảnh từ máy bay không người lái) công cụ có thể gọi sai mà vẫn "
        "tỏ ra chắc. Khi đó hãy chụp cận một lá, lá chiếm gần hết khung hình.",
        "Công cụ chỉ nhìn ảnh, không thay được cán bộ kỹ thuật xem trực tiếp tại vườn.",
        "Có hai tình trạng (đốm nâu, khô cành; loét lá, đốm viền vàng) công cụ nhận ra hình dạng nhưng chưa nói chắc "
        "được nguyên nhân.",
        "Thời tiết chỉ giúp xếp việc gấp hay chưa, không làm đổi kết quả xem ảnh.",
        "Công cụ không kê đơn thuốc. Tên thuốc và liều lượng hãy hỏi cán bộ kỹ thuật.",
    ]


def orchard_text(total: int, diseased: int, healthy: int, need_review: int, strange: int = 0) -> str:
    parts = [f"{diseased} ảnh có bệnh hoặc sâu hại", f"{healthy} ảnh lá khỏe"]
    if need_review - strange:
        parts.append(f"{need_review - strange} ảnh chưa rõ, cần chụp lại")
    if strange:
        parts.append(f"{strange} ảnh không nhận ra cây")
    return f"Trong {total} ảnh: " + ", ".join(parts) + "."
