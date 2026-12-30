"""Render the audited numbers to Markdown and offline HTML."""
from pathlib import Path
import csv,json,hashlib,html,re
O=Path(__file__).resolve().parent
def load(n):return json.loads((O/n).read_bytes())
def rows(n):
    with (O/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def put(n,t):(O/n).write_text(t,encoding='utf8')
def pct(x):return f'{100*x:.2f}%'.replace('.',',') if x is not None else '—'
def num(x):return f'{x:.5f}'.replace('.',',')
def pp(x):return f'{100*x:+.2f}'.replace('.',',')
m=load('FINAL_METRICS.json')
assert load('complete.json')['metrics_sha256']==hashlib.sha256((O/'FINAL_METRICS.json').read_bytes()).hexdigest()
d=m['D1'];e=m['D2'];g=m['D3'];u=m['D4'];q=d['M2'];w=e['M2'];z=g['all'];b=d.get('B08')
labs=m['classes']
val=load('validation.json')
arch={k:v['arch'] for k,v in val['checks'].items()}
best=max(d,key=lambda k:d[k]['macro_f1'])
sections=[];parts=[]
def section(title):
    sections.append(title);parts.append(('title',title))
def para(t):parts.append(('text',t))
def table(h,rr):parts.append(('table',[h,*rr]))
def pic(n):parts.append(('image',next(O.glob(f'{n:02}_*.png')).name))
def cm(a):table(['Thật ↓ / Dự đoán →',*labs],[[l,*r] for l,r in zip(labs,a['matrix'])])
def perclass(a):
    table(['Lớp','n','Precision','Recall','F1'],[[l,a['support'][j],*[pct(a[k][j]) for k in ('precision','recall','f1')]] for j,l in enumerate(labs)])
def modelrow(k,a):return [k,a['correct'],a['wrong'],*[pct(a[y]) for y in ['accuracy','macro_precision','macro_recall','macro_f1']]]
header=['Run','Đúng','Sai','Accuracy','P macro','R macro','F1 macro']
summary=f"M2 đúng {q['correct']}/820 ảnh Test nội bộ và {w['correct']}/40 ảnh ngoài. Trên D3, {z['false_accept']}/40 ảnh ngoài phạm vi vẫn được chấp nhận. Ngưỡng 0,55 không đủ để xác nhận đầu vào là lá cà chua thuộc bốn lớp."
section('01   Kết quả D1 · Test nội bộ')
para(summary)
para(f"{best} có Macro-F1 cao nhất trong lượt này ({pct(d[best]['macro_f1'])}). M2 đã được chọn theo Validation trước khi mở Test. Kết quả cuối không thay đổi lựa chọn.")
pic(1)
para('B08 (DenseNet121) đúng 794/820, cao hơn ULP 42 ảnh và M2 32 ảnh trên D1. Trên D2, B08 chỉ đúng 11/40 so với 13/40 của M2. Chênh lệch hai ảnh trên tập nhỏ chưa đủ để khẳng định mô hình nào tốt hơn ngoài thực địa.')
table(header,[modelrow(k,d[k]) for k in sorted(d,key=lambda k:-d[k]['macro_f1'])])
para('So sánh probe trực tiếp giữa B01–B10 và ULP. M0/M1 tiếp tục học head bằng CE/WCE. M2/M3 mở thêm stage cuối và norm với CE/WCE. Chênh lệch tính bằng điểm phần trăm trên cùng 820 ID, một seed.')
table(['Đối chiếu','Δ Accuracy','Δ F1 macro','Δ Recall Early'],[[a+' − '+b,pp(d[a]['accuracy']-d[b]['accuracy']),pp(d[a]['macro_f1']-d[b]['macro_f1']),pp(d[a]['recall'][1]-d[b]['recall'][1])] for a,b in [('ULP','B08'),('M1','M0'),('M2','M0'),('M3','M1'),('M3','M2')] if b in d])
pic(2);perclass(q);pic(3)
para('Mọi ma trận dùng hàng thật và cột dự đoán, theo thứ tự Healthy, Early Blight, Late Blight, Leaf Mold. FINAL_METRICS.json lưu ma trận, số mẫu và chỉ số từng lớp cho từng run. MODEL_COMPARISON.csv chứa các chỉ số để đối chiếu nhanh.')
section('02   Hiệu chỉnh và ngưỡng · M2')
cal=m['calibration']
pic(4)
table(['Cấu hình','ECE','NLL','Brier','Accuracy'],[[l,num(a['ece']),num(a['nll']),num(a['brier']),pct(a['accuracy'])] for l,a in zip(['T = 1','T = 0,45829121664014927'],cal.values())])
para('Dùng nguyên policy.metrics. ECE là trung bình có trọng số theo số mẫu của độ lệch tuyệt đối giữa tỷ lệ đúng và confidence trung bình, 10 khoảng đều [0,1], mốc 1 thuộc khoảng cuối. NLL dùng log tự nhiên. Brier cộng bình phương sai số bốn lớp rồi lấy trung bình theo ảnh. Temperature scaling giữ nguyên argmax.')
para('Chấp nhận khi max softmax(z/T) ≥ 0,55 trước làm tròn. Coverage tính trên toàn tập. Selective risk là tỷ lệ sai trong nhóm OK. Các ảnh UNCERTAIN vẫn được tính trong Accuracy và Macro-F1 chung.')
table(['Tập','OK','UNCERTAIN','Coverage','Sai OK','Accuracy OK','Risk OK'],[[k,a['ok_count'],a['review_count'],pct(a['coverage']),a['wrong_ok'],pct(a['accuracy_ok']),pct(a['selective_risk'])] for k,a in [('D1',q),('D2',w)]])
para('T được khớp trên 204 ảnh cal. Ngưỡng được chọn trên 204 ảnh threshold. Mục tiêu 95% đúng trong nhóm OK ở thời điểm chọn không bảo đảm trên dữ liệu mới.')
para('Trên Test, cả ECE, NLL và Brier đều tăng sau hiệu chỉnh. Kết quả tốt hơn khi khớp trên cal không lặp lại ở đây. Chỉ 8 ảnh được chuyển xem lại, còn 51 dự đoán sai trong nhóm OK. Accuracy nhóm OK là 93,72%, dưới mục tiêu thiết kế 95%.')
section('03   D2 · 40 ảnh ngoài')
pic(5)
table(header,[modelrow(k,a) for k,a in e.items()])
table(['Run','Δ Accuracy (điểm %)','Δ F1 macro (điểm %)'],[[k,pp(a['accuracy']-d[k]['accuracy']),pp(a['macro_f1']-d[k]['macro_f1'])] for k,a in e.items() if k in d])
para('Chênh lệch lấy D2 trừ D1. Mỗi nguồn có 5 ảnh mỗi lớp. A là bộ dữ liệu Pakistan theo tác giả. PlantDoc bổ sung theo phê duyệt.')
para('M2 giảm 60,43 điểm phần trăm Accuracy. Mô hình dự đoán Late Blight cho 36/40 ảnh, gồm cả 10 ảnh mang nhãn Healthy. Có 24 dự đoán sai trong 37 trường hợp OK. Kết quả 6/20 ở A và 7/20 ở PlantDoc cho thấy vấn đề xuất hiện ở cả hai nguồn. Dữ liệu này chưa cho phép tách nguyên nhân do bối cảnh chụp, bệnh hay nhãn.')
table(header,[modelrow(k+' · '+s,a) for k,t in m['D2_sources'].items() for s,a in t.items()])
for k,a in e.items():
    para(k+' · Ma trận và kết quả từng lớp trên D2')
    cm(a);perclass(a)
section('04   D3 · Phản ứng ngoài phạm vi')
pic(6)
groups={'all':'Tổng','other_tomato_disease':'Bệnh cà chua khác','other_species':'Lá loài khác','non_leaf_object':'Đồ vật'}
table(['Nhóm','n','OK','UNCERTAIN','Chấp nhận nhầm','Xem lại'],[[groups[k],r['n_valid'],r['false_accept'],r['uncertain'],pct(r['false_accept_rate']),pct(r['review_rate'])] for k,r in g.items()])
table(['Confidence','Trung bình','Min','Q1','Trung vị','Q3','Max'],[[groups[k],*[pct(a['confidence'][j]) for j in ['mean','min','p25','median','p75','max']]] for k,a in g.items()])
para('Tỷ lệ chấp nhận nhầm là OK/n trong từng nhóm. Không có y_true bốn lớp. Histogram 10 khoảng và tỷ lệ theo nguồn có trong FINAL_METRICS.json. D3 gồm 21 ảnh công khai và 19 ảnh tự chụp, trong đó có 10 lá loài khác và 9 đồ vật. Có 9/10 đồ vật được nhận là OK. Khi trình diễn, cần giải thích rằng OK mô tả điểm dự đoán, không xác thực đối tượng hoặc bệnh.')
section('05   Phân tích lỗi · D1')
pic(8)
para(f"Early Blight → Late Blight có {q['early_as_late']} ca, chiều ngược lại có {q['late_as_early']} ca. Quy tắc đã đăng ký chọn lỗi confidence cao nhất của mỗi chiều nếu có, rồi thêm các lỗi còn lại theo confidence giảm dần, hòa theo sample_id, tối đa 20. Hình minh họa lấy 6 dòng đầu. ERRORS.csv lưu đầy đủ ID nguồn.")
table(['Mã','Nhãn thật','Dự đoán','Confidence','Trạng thái'],[[f'E{j:02}',labs[int(r['y_true'])],labs[int(r['y_pred'])],pct(float(r['confidence'])),r['status']] for j,r in enumerate(rows('ERRORS.csv'),1)])
para('Vùng tổn thương có màu hoặc hình dạng tương tự có thể góp phần gây nhầm giữa hai lớp blight. Đây là giả thuyết cần chuyên gia đối chiếu. Lỗi có điểm cao cho thấy confidence không xác thực nhãn bệnh. Nhóm minh họa được chọn có chủ đích, không dùng để ước lượng tần suất.')
para('Ảnh minh họa D1 trích từ TomatoCare 4 classes, Thanh Hai Nguyễn / PlantVillage. Nguồn https://www.kaggle.com/datasets/thanhhainguyn/tomatocare-tomato-leaf-disease-4-classes · Hình ghép và chú thích sử dụng CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/.')
section('06   EXP08 · Ảnh thực địa')
pic(7)
para(f"{u['changed_count']}/14 cặp đổi lớp ({pct(u['prediction_change_rate'])}). Coverage ảnh gốc {pct(u['coverage']['original'])}, ROI {pct(u['coverage']['roi'])}. Chênh lệch confidence trung bình ROI trừ gốc {pp(u['mean_confidence_difference'])} điểm phần trăm.")
table(['Gốc ↓ / ROI →','OK','UNCERTAIN'],[[k,u[k+'_to_OK'],u[k+'_to_UNCERTAIN']] for k in ['OK','UNCERTAIN']])
table(['Mã','Lớp gốc','Điểm','Lớp ROI','Điểm','Δ điểm %','Gốc → ROI'],[[r['parent_id'],r['original_class'],pct(float(r['original_confidence'])),r['roi_class'],pct(float(r['roi_confidence'])),pp(float(r['confidence_difference'])),r['original_status']+' → '+r['roi_status']] for r in rows('D4_ROI_RESULTS.csv')])
para('UNVERIFIED cho toàn bộ 14 cặp. Chưa có nhãn bệnh đã xác minh nên không tính Accuracy hoặc kết luận crop làm tăng độ chính xác.')
para('F031, F035 và F036 đổi lớp. F028 chuyển từ OK sang UNCERTAIN, F036 đổi theo chiều ngược lại. Vì vậy coverage giữ ở 13/14 dù hai ảnh cụ thể thay đổi trạng thái.')
section('07   Giới hạn và diễn giải')
limits=['D1 Test đã từng dùng trong học phần. Không coi là tập hoàn toàn chưa quan sát. Đã giữ nguyên 820 ảnh, kể cả ảnh có nguy cơ cùng lá. Có 26 cặp pHash ≤6 xuyên tập và 158 nhóm tên theo quy tắc rộng, 88 nhóm liên quan Train–Test. Các nhóm có thể chồng lấn, chưa xác minh danh tính lá.',
'Leaf 170 ở Train mang nhãn Late Blight, 170.1 ở threshold mang nhãn Healthy. Hai ảnh tương tự, chưa xác nhận cùng lá hoặc căn cứ đổi nhãn. Giữ nguyên split, nhãn và ngưỡng.',
'D2 chỉ 40 ảnh. Một ảnh tương ứng 2,5 điểm phần trăm Accuracy, hoặc 5 điểm trong mỗi nguồn. Tomato leaf được quy đổi Healthy theo nhãn nguồn, thiếu xác nhận cây khỏe. Tomato mold leaf được quy đổi Leaf Mold, chưa xác nhận tác nhân, không gộp Cercospora. Ảnh web có nguy cơ trùng nguồn. Không suy rộng cho vườn thực tế.',
'D3 là tập tình huống ngoài phạm vi có chủ đích. Tỷ lệ OK phụ thuộc thành phần nhóm, bối cảnh và nền. Chính sách confidence không phải bộ phát hiện OOD hoàn chỉnh.',
'D4 có 14 ảnh cha F025–F038 và 14 ROI cố định, có thể cùng cảnh, cây hoặc lá. F025, F027, F038 có thể từng dùng thử giao diện. Không coi các cặp là độc lập, không công bố ảnh cá nhân.','Dự đoán Test baseline chạy tại máy, khác môi trường Kaggle. Đối chiếu Validation không chứng minh đồng nhất số học trên Test. Các so sánh một seed có tính mô tả.']
for t in limits:para(t)
put('LIMITATIONS.md','# Giới hạn S8\n\n'+'\n\n'.join(limits))
section('08   Giao thức và bằng chứng')
table(['Mã trong chỉ thị','Mã gốc','Nội dung'],[['EXP01','EXP01, EXP02, EXP06','Probe, đối chứng và D1 Test'],['EXP02, EXP03','EXP05','Hiệu chỉnh và chuyển xem lại'],['EXP04, EXP05, EXP06','EXP06','D2, D3 và phân tích lỗi'],['EXP08','EXP08 bổ sung','So sánh ảnh gốc với ROI']])
para('EXP03, EXP04 và EXP07 gốc thuộc các lượt trước. Không chạy lại. M2 UniRepLKNet-A epoch 2, m2-a763909c359c, RGB 224×224 bilinear, chuẩn hóa ImageNet theo model_contract.json. M2 chạy ONNX Runtime CPU, ULP/M0/M1/M3 dùng checkpoint strict qua S7. D2 và D3 dùng evaluate.py final, D4 dùng exp08.py --run-approved.')
para('D1 B01–B10 dùng loader AI Lab, trọng số ImageNet và head Kaggle đã kiểm SHA. PyTorch CPU FP32, batch 32, TF32 tắt, Python 3.13.14, torch 2.8.0+cu128, torchvision 0.23.0+cu128. Kaggle tham chiếu dùng Tesla T4, Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130. Không dùng kết quả Test Kaggle. Điều kiện trước khóa là 408/408 top-1 và sai lệch confidence tối đa ≤0,001. Từng tensor đầu vào khớp preprocessing Lab và notebook.')
table(['Run','Kiến trúc','Khớp Validation','Max |Δ confidence|'.replace('|',''),'D1'],[[k,v['arch'],str(v['hits'])+'/408',f"{v['max_conf_delta']:.8f}",'Hoàn tất' if k in d else 'Thiếu'] for k,v in val['checks'].items()])
para('SHA-256 giao thức '+m['protocol_sha256'])
para('SHA-256 freeze '+m['freeze_sha256'])
para('Đối chiếu độc lập bằng verify.py với ID, nhãn và số lượng. Kiểm lại argmax và confidence từ logits, tổng ma trận, trạng thái và tệp complete. D4 kiểm tính nhất quán của cặp, chênh lệch và số lần chuyển trạng thái. Xem REPRODUCE.md để kiểm tra gói không cần chạy lại mô hình.')
md=['# TomatoCare · S8 · Đánh giá cuối']
page=[]
for kind,t in parts:
    if kind=='title':
        idx=sections.index(t)+1
        md.append('## '+t)
        page.append(f'<h2 id="s{idx}">{t}</h2>')
    elif kind=='text':md.append(t);page.append('<p>'+html.escape(t)+'</p>')
    elif kind=='table':
        md.append('\n'.join('| '+' | '.join(map(str,r))+' |' for r in [t[0],['---']*len(t[0]),*t[1:]]))
        page.append('<div class="scroll"><table>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in r)+'</tr>' for r in t)+'</table></div>')
    else:md.append(f'![{sections[idx-1]}]({t})');page.append(f'<a href="{t}"><img src="{t}" alt="{sections[idx-1]}"></a>')
put('S8_REPORT.md','\n\n'.join(md))
top="""<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>TomatoCare · S8</title>
<style>body{margin:0 auto;padding:4%;max-width:1180px;font:18px/1.6 Arial;color:#153448;background:white}header{color:#007b68;font-weight:bold;letter-spacing:2px}h1{font-size:clamp(32px,4.6vw,60px);line-height:1.08}h2{margin-top:65px;border-top:3px solid #007b68;padding-top:20px;scroll-margin-top:80px}section,nav{display:flex;gap:12px;flex-wrap:wrap}article{flex:1;min-width:185px;padding:18px;background:#eef6f5;border-radius:12px}article:nth-child(3){background:#fff2e8}b{display:block;font-size:35px}nav{position:sticky;top:0;background:white;padding:12px 0;border-bottom:1px solid #dde8ea}a{color:#006957;font-weight:bold;text-decoration:none}nav a{font-size:15px;padding-right:9px}img{width:100%}p{overflow-wrap:anywhere}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-size:16px}td{padding:9px;border-bottom:1px solid #d9e7ea;white-space:nowrap}tr:nth-child(even){background:#f5f9fa}tr:first-child{background:#153448;color:white;font-weight:bold}@media print{nav{display:none}h2{break-before:page}tr,img{break-inside:avoid}}</style><header>TOMATOCARE　 /　 S8　 /　 M2</header><h1>Đánh giá cuối trên bốn tập ảnh</h1>"""
put('index.html',top+'<section>'+''.join(f'<article><b>{v}</b>{l}</article>' for l,v in [('D1 · Accuracy',pct(q['accuracy'])),('D2 · Accuracy',pct(w['accuracy'])),('D3 · Chấp nhận nhầm',pct(z['false_accept_rate'])),('D4 · Đổi lớp',str(u['changed_count'])+'/14')])+'</section><nav>'+''.join(f'<a href="#s{i}">{t}</a>' for i,t in enumerate(['D1','Hiệu chỉnh','D2','D3','Lỗi','D4','Giới hạn','Giao thức'],1))+'<a href="MODEL_COMPARISON.csv">CSV ↗</a><a href="FINAL_METRICS.json">JSON ↗</a></nav>'+''.join(page)+'</html>')
