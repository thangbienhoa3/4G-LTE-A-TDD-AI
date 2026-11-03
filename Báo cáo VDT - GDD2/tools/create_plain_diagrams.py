"""Create editable draw.io diagrams and vector PDFs from the same cell geometry."""
from pathlib import Path
import math
import xml.etree.ElementTree as ET
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1] / 'figures'
pdfmetrics.registerFont(TTFont('TimesVN', 'C:/Windows/Fonts/times.ttf'))
pdfmetrics.registerFont(TTFont('TimesVNBold', 'C:/Windows/Fonts/timesbd.ttf'))


class Diagram:
    """Use explicit draw.io cells so diagrams remain editable without a renderer."""
    def __init__(self, name, width, height):
        self.name, self.width, self.height = name, width, height
        self.items = []
        self.xml = ET.Element('mxfile', host='app.diagrams.net')
        page = ET.SubElement(self.xml, 'diagram', name=name, id=name)
        model = ET.SubElement(page, 'mxGraphModel', page='1', pageWidth=str(width), pageHeight=str(height))
        self.cells = ET.SubElement(model, 'root')
        ET.SubElement(self.cells, 'mxCell', id='0')
        ET.SubElement(self.cells, 'mxCell', id='1', parent='0')

    def box(self, text, x, y, w, h, size=15, bold=False, border=True):
        ident = 'n' + str(len(self.items))
        style = ('rounded=0;whiteSpace=wrap;html=0;fillColor=#ffffff;'
                 f'strokeColor={"#000000" if border else "none"};fontColor=#000000;'
                 f'fontFamily=Times New Roman;fontSize={size};fontStyle={int(bold)};')
        cell = ET.SubElement(self.cells, 'mxCell', id=ident, value=text, style=style, vertex='1', parent='1')
        ET.SubElement(cell, 'mxGeometry', x=str(x), y=str(y), width=str(w), height=str(h), **{'as':'geometry'})
        self.items.append(('box', text, x, y, w, h, size, bold, border))
        return ident

    def line(self, points, arrow=True):
        cell = ET.SubElement(self.cells, 'mxCell', id='e'+str(len(self.items)), edge='1', parent='1',
                             style='edgeStyle=none;rounded=0;strokeColor=#000000;endArrow='+('block' if arrow else 'none')+';')
        geom = ET.SubElement(cell, 'mxGeometry', relative='1', **{'as':'geometry'})
        ET.SubElement(geom, 'mxPoint', x=str(points[0][0]), y=str(points[0][1]), **{'as':'sourcePoint'})
        ET.SubElement(geom, 'mxPoint', x=str(points[-1][0]), y=str(points[-1][1]), **{'as':'targetPoint'})
        if len(points)>2:
            bends=ET.SubElement(geom, 'Array', **{'as':'points'})
            for x,y in points[1:-1]: ET.SubElement(bends,'mxPoint',x=str(x),y=str(y))
        self.items.append(('line',points,arrow))

    def save(self):
        ROOT.mkdir(exist_ok=True)
        ET.ElementTree(self.xml).write(ROOT/(self.name+'.drawio'), encoding='utf-8', xml_declaration=True)
        out=canvas.Canvas(str(ROOT/(self.name+'.pdf')), pagesize=(self.width,self.height))
        out.setTitle(self.name)
        for kind,*args in self.items:
            if kind=='box':
                text,x,y,w,h,size,bold,border=args
                if border: out.rect(x,self.height-y-h,w,h,stroke=1,fill=0)
                out.setFont('TimesVNBold' if bold else 'TimesVN',size)
                lines=text.split('\n'); leading=size*1.15
                first=self.height-(y+h/2)+(len(lines)-1)*leading/2-size*.32
                for i,line in enumerate(lines): out.drawCentredString(x+w/2,first-i*leading,line)
            else:
                points,arrow=args
                path=out.beginPath();path.moveTo(points[0][0],self.height-points[0][1])
                for x,y in points[1:]:path.lineTo(x,self.height-y)
                out.drawPath(path)
                if arrow:
                    (x0,y0),(x1,y1)=points[-2:];a=math.atan2(y1-y0,x1-x0)
                    p=out.beginPath();p.moveTo(x1,self.height-y1)
                    for turn in (-.45,.45):
                        p.lineTo(x1-7*math.cos(a+turn),self.height-(y1-7*math.sin(a+turn)))
                    p.close();out.drawPath(p,fill=1)
        out.save()


def pilot_packing():
    """Show pilot packing at one subcarrier using shared draw.io/PDF geometry.

    Call this function alone to regenerate the report figure. The intermediate
    draw.io file may be removed after the vector PDF and report are verified.
    """
    d = Diagram('pilot_packing', 940, 590)
    d.box('Cùng dữ liệu tại một sóng mang con k', 170, 5, 600, 32, 21, True, False)
    d.box('TEACHER: hai cột pilot', 20, 52, 420, 30, 19, True, False)
    d.box('STUDENT: pilot thành kênh', 500, 52, 420, 30, 19, True, False)
    d.box('Loại đặc trưng', 20, 94, 180, 30, 16, True)
    d.box('Pilot 1', 200, 94, 120, 30, 16, True)
    d.box('Pilot 2', 320, 94, 120, 30, 16, True)
    for row, label in enumerate(('Re DMRS', 'Im DMRS', 'log-noise DMRS', 'log-power DMRS')):
        y = 124 + 36 * row
        d.box(label, 20, y, 180, 36, 16)
        d.box('Giá trị 1', 200, y, 120, 36, 16)
        d.box('Giá trị 2', 320, y, 120, 36, 16)
    d.box('5 đặc trưng SRS + Doppler\nDùng chung, lặp ở hai cột', 20, 286, 420, 58, 17)
    d.line([(440, 194), (500, 194)])
    d.box('8 kênh DMRS, giữ đủ hai pilot\nRe₁, Re₂, Im₁, Im₂,\nlog-noise₁, log-noise₂,\nlog-power₁, log-power₂', 500, 124, 420, 144, 18)
    d.line([(440, 315), (500, 315)])
    d.box('5 kênh SRS + 1 kênh Doppler\nChỉ giữ một bản', 500, 286, 420, 58, 17)
    for x, shape, stem, hidden in (
        (20, '[N, 10, K, 2]', 'Stem 1×1: 10 → 32 tại từng pilot', '[N, 32, K, 2]\nBackbone trên lưới K × 2'),
        (500, '[N, 14, K] = [N, 4×2 + 5 + 1, K]', 'Stem kernel 1: 14 → 32, trộn hai pilot', '[N, 32, K]\nBackbone chỉ theo tần số K'),
    ):
        d.box(shape, x, 365, 420, 32, 18, True, False)
        d.box(stem, x, 421, 420, 42, 17)
        d.line([(x + 210, 397), (x + 210, 421)])
        d.box(hidden, x, 489, 420, 58, 18)
        d.line([(x + 210, 463), (x + 210, 489)])
    d.box('Không lấy trung bình hai pilot. N = B × R; K: số sóng mang con.', 40, 558, 860, 24, 17, False, False)
    d.save()


def resource_grid():
    d=Diagram('resource_grid',650,390)
    d.box('Một subframe đường lên, normal CP',90,4,520,28,18,True,False)
    x,y,cw,ch=100,75,34,19
    for row in range(12):
        d.box(str(11-row),65,y+row*ch,30,ch,12,False,False)
        for col in range(14):
            d.box('D' if col in (3,10) else '',x+col*cw,y+row*ch,cw,ch,12,col in (3,10))
    for col in range(14):d.box(str(col),x+col*cw,45,cw,25,13,False,False)
    for col in (3,10):d.box('DMRS',x+col*cw-10,27,54,20,12,True,False)
    d.box('SC',23,165,30,25,15,True,False)
    d.box('Symbol l (chỉ số từ 0)',210,309,260,25,15,False,False)
    d.line([(100,339),(576,339)],True)
    d.box('Thời gian',250,343,180,25,14,False,False)
    d.box('12 SC = 1 PRB; D: DMRS; ô trống: RE dữ liệu',100,368,476,20,14,False,False)
    d.save()


def overall():
    d=Diagram('network_overview',850,760)
    d.box('DMRS + SRS/mask + noise/power + Doppler',160,8,530,36,18,True)
    d.box('Chuẩn hóa và tạo đặc trưng',210,64,430,36,17)
    d.line([(425,44),(425,64)])
    for x,title,pack,stem,head in [
        (20,'TEACHER','Giữ riêng hai pilot\n[N, 10, K, 2]','Conv2D 1×1: 10 → 32','Ghép hai pilot: 32 × 2 → 64\nHead 1×1: 64 → 28'),
        (455,'STUDENT','Gộp pilot vào đặc trưng\n[N, 14, K]','Conv1D kernel 1: 14 → 32','Head kernel 1: 32 → 28')]:
        cx=x+175
        d.box(title,x,118,140,24,18,True,False)
        d.box(pack,x,150,350,48,16)
        d.line([(425,100),(425,110),(cx,110),(cx,150)])
        d.box(stem,x,218,350,34,16);d.line([(cx,198),(cx,218)])
        for i in range(4):
            by=272+i*52
            d.box(f'Residual block {i+1} + FiLM (d = {2**i})',x,by,350,34,16)
            d.line([(cx,252 if i==0 else by-18),(cx,by)])
        d.box(head,x,490,350,48,16);d.line([(cx,462),(cx,490)])
        d.box('Hiệu chỉnh ΔH: [B, R, 2, K, 14]',x,558,350,34,15)
        d.line([(cx,538),(cx,558)])
        d.box('+',cx-18,622,36,32,20,True)
        d.line([(cx,592),(cx,622)])
        d.box('H = H₀ + ΔH',x,684,350,36,18,True)
        d.line([(cx,654),(cx,684)])
        d.box('H₀: nội suy DMRS',x+215,631,130,22,13,False,False)
        d.line([(x+215,638),(cx+18,638)])
    d.box('N = B × R; mỗi nhánh thu dùng chung trọng số',170,732,510,22,14,False,False)
    d.save()


def residuals():
    d=Diagram('residual_blocks',920,765)
    for x,title,steps in [
        (55,'TEACHER', ['GroupNorm (1 group)','SiLU','Depthwise 3×3 (d, 1)','Pointwise 32 → 64','SiLU','Pointwise 64 → 32']),
        (520,'STUDENT',['Depthwise 1D kernel 3 (d)','BatchNorm','ReLU','Pointwise 32 → 64','ReLU','Pointwise 64 → 32'])]:
        cx=x+150
        d.box(title,x,4,300,25,18,True,False)
        d.box('Đầu vào x',x,40,300,32,17)
        for i,label in enumerate(steps):
            y=94+i*57
            d.box(label,x,y,300,36,17)
            d.line([(cx,72 if i==0 else y-21),(cx,y)])
        d.box('+',cx-20,466,40,34,20,True)
        d.line([(cx,415),(cx,466)])
        d.line([(cx,83),(x-30,83),(x-30,483),(cx-20,483)])
        d.box('FiLM: (1 + γ)r + β',x,531,300,40,17)
        d.line([(cx,500),(cx,531)])
        d.box('Đầu ra h',x,603,300,32,17)
        d.line([(cx,571),(cx,603)])
        d.box('z → Linear → γ, β',x,674,300,36,16)
        d.line([(x+300,692),(x+330,692),(x+330,551),(x+300,551)])
    d.box('Depthwise: nối các SC cùng feature. Pointwise: trộn feature tại cùng SC.',40,729,840,26,16,False,False)
    d.save()


def depthwise_vector():
    """Show eight independent frequency lanes with three shared kernel taps."""
    d=Diagram('depthwise_vector',1020,420)
    d.box('Một feature c; một vector FP32 gồm 8 lane',120,5,860,30,22,True,False)
    for lane in range(8):
        x=205+lane*96
        d.box('lane '+str(lane),x,45,88,24,16,False,False)
    for row,(label,shift,weight) in enumerate([
        ('Lân cận trái','−d','w₀'),('Vị trí giữa','','w₁'),('Lân cận phải','+d','w₂')]):
        y=87+row*62
        d.box(label+' × '+weight,3,y,190,34,18,False,False)
        for lane in range(8):
            index='k'+('+'+str(lane) if lane else '')+shift
            d.box('x['+index+']',205+lane*96,y,88,34,14)
    d.box('Cộng 3 tích + bias; ReLU',205,286,760,36,20)
    for lane in range(8):
        x=249+lane*96
        bus=x+48
        d.line([(x+44,104),(bus,104),(bus,265),(x,265),(x,286)])
        d.line([(x+44,166),(bus,166)],False)
        d.line([(x+44,228),(bus,228)],False)
        d.line([(x,322),(x,354)])
        d.box('y[k'+('+'+str(lane) if lane else '')+']',205+lane*96,354,88,34,16)
    d.box('8 SC đầu ra độc lập; w₀, w₁, w₂ và bias dùng chung trong cùng feature.',50,394,930,22,18,False,False)
    d.save()


def residual_film_fusion():
    """Contrast intermediate tensor writes with one fused elementwise pass."""
    d=Diagram('residual_film_fusion',1100,500)
    d.box('Cùng phép tính: y = (x + p) × (1 + γ) + β',120,8,860,35,24,True,False)
    d.box('TÁCH THÀNH BA BƯỚC',30,65,1040,25,20,True,False)
    top=[('Đọc x, p\nCộng residual',20,120,190),
         ('Ghi r = x + p\nĐọc lại r',240,120,170),
         ('Nhân gain\n× (1 + γ)',440,120,180),
         ('Ghi t = r × gain\nĐọc lại t',650,120,190),
         ('Cộng β\nGhi y',870,120,190)]
    for label,x,y,w in top:d.box(label,x,y,w,66,20)
    for left,right in zip(top,top[1:]):
        d.line([(left[1]+left[3],153),(right[1],153)])
    d.box('Hai tensor trung gian r và t được ghi ra rồi đọc lại.',100,207,900,28,19,False,False)
    d.box('GỘP TRONG MỘT VÒNG VECTOR',30,267,1040,25,20,True,False)
    d.box('Đọc x, p\nMỗi lần 8 SC',20,330,220,70,20)
    d.box('Thanh ghi SIMD\nr = x + p → t = r × (1 + γ) → y = t + β',300,330,510,70,20)
    d.box('Ghi y\nMỗi lần 8 SC',870,330,190,70,20)
    d.line([(240,365),(300,365)])
    d.line([(810,365),(870,365)])
    d.box('Gain, bias: dùng chung theo feature',300,429,510,30,19,False,False)
    d.line([(555,429),(555,400)])
    d.box('Không ghi tensor trung gian r, t ra bộ nhớ.',100,470,900,24,19,False,False)
    d.save()



def conv2d_calculation():
    """Illustrate standard Conv2D for one RGB sample, stride 1, no padding.

    The numeric example computes the first output channel at its top-left
    position with three 2-by-2 kernel slices and a scalar bias.
    """
    d = Diagram('conv2d_calculation', 940, 640)
    d.box('Conv2D chuẩn: lọc theo không gian và cộng trên các kênh', 10, 4, 920, 32, 22, True, False)
    d.box('Một mẫu đầu vào', 15, 48, 240, 25, 18, True, False)
    for c, name in enumerate(('R', 'G', 'B')):
        x = 30 + c * 78
        d.box(name, x, 80, 64, 22, 17, True, False)
        for i in range(4):
            for j in range(4):
                d.box('•' if i < 2 and j < 2 else '', x + j*16, 108+i*16, 16, 16, 10)
    d.box('3 kênh × 4 hàng × 4 cột', 15, 183, 250, 26, 17, False, False)
    d.line([(270, 138), (325, 138)])
    d.box('2 bộ lọc độc lập\nMỗi bộ: 3 × 2 × 2 trọng số\n+ 1 bias', 325, 95, 285, 86, 18)
    d.box('Stride = 1; padding = 0; dilation = 1', 283, 194, 365, 25, 16, False, False)
    d.line([(610, 138), (665, 138)])
    for c in range(2):
        x=695+c*102
        d.box('Kênh ra '+str(c+1), x-20, 80, 100, 23, 17, True, False)
        for i in range(3):
            for j in range(3):
                d.box('12' if c == 0 and i == 0 and j == 0 else '', x+j*20, 110+i*20, 20, 20, 12)
    d.box('2 kênh × 3 hàng × 3 cột', 660, 183, 270, 26, 17, False, False)
    d.box('Bộ lọc trượt theo hàng và cột; cùng trọng số được dùng lại tại mỗi vị trí.', 15, 233, 910, 30, 18, False, False)
    d.line([(20, 278), (920, 278)], False)
    d.box('Tính ô đầu tiên của kênh ra 1 (ô mang giá trị 12 ở trên)', 20, 292, 900, 28, 20, True, False)
    patches = (((1,2),(3,4)), ((2,0),(1,3)), ((0,1),(2,1)))
    kernels = (((1,0),(0,1)), ((0,1),(1,0)), ((1,1),(0,1)))
    for c, name in enumerate(('R', 'G', 'B')):
        x=25+c*310
        d.box('Vùng 2 × 2 trên kênh '+name, x, 337, 270, 26, 17, True, False)
        for values, offset in ((patches[c], 20), (kernels[c], 160)):
            for i in range(2):
                for j in range(2):
                    d.box(str(values[i][j]), x+offset+j*33, 377+i*33, 33, 33, 18)
        d.box('×', x+102, 390, 32, 30, 23, False, False)
        d.box('Dữ liệu', x+10, 450, 90, 24, 16, False, False)
        d.box('Trọng số', x+145, 450, 100, 24, 16, False, False)
        terms=('1×1 + 2×0 + 3×0 + 4×1 = 5', '2×0 + 0×1 + 1×1 + 3×0 = 1', '0×1 + 1×1 + 2×0 + 1×1 = 2')
        d.box(terms[c], x-5, 487, 290, 26, 17, False, False)
    d.box('Nhân từng cặp tương ứng, rồi cộng trong từng kênh.', 15, 527, 910, 25, 18, False, False)
    d.box('y₁[0,0] = 5 + 1 + 2 + bias = 5 + 1 + 2 + 4 = 12', 70, 565, 800, 38, 21, True)
    d.box('Kênh ra 2 dùng bộ trọng số và bias riêng. Chưa áp dụng hàm kích hoạt.', 15, 611, 910, 24, 17, False, False)
    d.save()


def training_backpropagation():
    """Number one-time teacher preparation and the ordered mini-batch loop."""
    d = Diagram('training_backpropagation', 940, 690)
    d.box('Thứ tự thực hiện khi huấn luyện student', 10, 5, 920, 32, 23, True, False)
    d.box('0. CHUẨN BỊ MỘT LẦN: teacher cố định ở chế độ đánh giá\nLưu đích T cho tập huấn luyện ở cả hai chế độ SRS; không tính gradient teacher.',
          20, 52, 900, 66, 19)
    d.box('Mỗi mini-batch: thực hiện lần lượt 1 → 2 → 3 → 4 → 5 → 6',
          20, 129, 900, 28, 19, True, False)
    d.box('1. CHUẨN BỊ NHÓM MẪU\nChọn mẫu và trạng thái dùng SRS.\nChọn T cùng trạng thái SRS từ bước 0.\nKhông cộng dồn gradient bước trước.',
          25, 177, 405, 108, 18)
    d.box('2. LAN TRUYỀN TIẾN STUDENT\nStem → blocks/FiLM → head\nĜ = nội suy + hiệu chỉnh\nĐầu ra: [B, R, 2, K, 14]',
          510, 177, 405, 108, 18)
    d.line([(430, 231), (510, 231)])
    d.box('3. TÍNH LOSS\nLtruth: NMSE giữa Ĝ và nhãn G\nLKD: sai số với T đã dừng gradient\nL = Ltruth + λ LKD',
          510, 339, 405, 108, 18)
    d.line([(712, 285), (712, 339)])
    d.box('4. LAN TRUYỀN NGƯỢC\nTính gradient ∂L/∂θ\nQua head, blocks, FiLM và stem.\nChưa cập nhật trọng số.',
          25, 339, 405, 108, 18)
    d.line([(510, 393), (430, 393)])
    d.box('5. CHẶN GRADIENT\nGiới hạn chuẩn gradient ở mức 1.\nFP32: không cần bỏ hệ số khuếch đại.',
          25, 501, 405, 88, 18)
    d.line([(227, 447), (227, 501)])
    d.box('6. CẬP NHẬT STUDENT\nAdamW dùng gradient đã chặn\nđể cập nhật tham số θ.',
          510, 501, 405, 88, 18)
    d.line([(430, 545), (510, 545)])
    d.line([(712, 589), (712, 619), (7, 619), (7, 164), (227, 164), (227, 177)])
    d.box('Lặp từ bước 1 với mini-batch mới và tham số vừa cập nhật',
          50, 625, 840, 26, 18, False, False)
    d.box('Validation chỉ chọn checkpoint; suy luận chỉ dùng lan truyền tiến của student.',
          20, 660, 900, 24, 17, False, False)
    d.save()


def backprop_scalar_example():
    """Illustrate chain-rule gradients with a scalar squared-error toy model."""
    d = Diagram('backprop_scalar_example', 940, 330)
    d.box('Ví dụ vô hướng: dự đoán y = w x; loss L = (y − t)²', 10, 8, 920, 32, 22, True, False)
    for x, text in ((20, 'Đầu vào x = 2'), (320, 'Trọng số w = 1\nDự đoán y = 2'), (650, 'Nhãn t = 3\nLoss L = 1')):
        d.box(text, x, 75, 270, 66, 20)
    d.line([(290, 108), (320, 108)])
    d.line([(590, 108), (650, 108)])
    d.box('∂L/∂w = (∂L/∂y) × x\n= (−2) × 2 = −4', 320, 190, 270, 66, 20)
    d.box('∂L/∂y = 2(y − t)\n= 2(2 − 3) = −2', 650, 190, 270, 66, 20)
    d.line([(785, 141), (785, 190)])
    d.line([(650, 223), (590, 223)])
    d.box('Gradient cho biết độ nhạy;\nbộ tối ưu dùng nó\nđể cập nhật trọng số.', 20, 183, 270, 80, 18)
    d.line([(320, 223), (290, 223)])
    d.box('Quy tắc dây chuyền: nhân các đạo hàm cục bộ để tính đạo hàm theo trọng số.', 10, 290, 920, 28, 18, False, False)
    d.save()


if __name__=='__main__':
    resource_grid()
    overall()
    residuals()
    depthwise_vector()
    residual_film_fusion()

