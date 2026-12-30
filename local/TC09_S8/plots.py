"""Offline figures. No inference."""
from pathlib import Path
import json,csv,hashlib,os
O=Path(__file__).resolve().parent
R=O.parent
os.environ['MPLCONFIGDIR']=str(O)
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
def read(n):
    with (O/n).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def load(n):return json.loads((O/n).read_bytes())
m=load('FINAL_METRICS.json')
d1=m['D1'];d2=m['D2'];d3=m['D3'];d4=m['D4']
labels=m['classes']
navy='#153448';green='#007B68';orange='#C35424';blue='#3066AE';gray='#607784';pale='#dce8ec'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.titleweight':'bold','figure.facecolor':'white','figure.dpi':110})
def pct(v):return f'{100*v:.1f}%'.replace('.',',')
def fig(title,subtitle,w=14,h=8,cols=1):
    f,ax=plt.subplots(1,cols,figsize=(w,h))
    f.subplots_adjust(left=.12,right=.96,top=.795,bottom=.14,wspace=.28)
    f.text(.04,.925,title,fontsize=23,weight='bold')
    f.text(.04,.858,subtitle,color=gray,fontsize=13)
    return f,ax
def save(f,name,foot):
    f.text(.04,.038,foot,color=gray,fontsize=11)
    f.savefig(O/(name+'.png'),dpi=165)
    plt.close(f)
def grid(a,axis='y'):
    a.grid(axis=axis,color=pale,lw=.8)
    a.set_axisbelow(True)
    a.tick_params(length=0,pad=7)
def grouped(a,labs,series):
    x=np.arange(len(labs))
    for j,(name,values,c) in enumerate(series):
        w=.8/len(series)
        bars=a.bar(x+(j-(len(series)-1)/2)*w,np.array(values)*100,w*.93,color=c,label=name)
        a.bar_label(bars,labels=[pct(v) for v in values],padding=4,size=11)
    a.set(xticks=x,xticklabels=labs,ylim=(0,113),ylabel='Tỷ lệ (%)')
    grid(a)
    a.legend(loc='upper center',bbox_to_anchor=(.5,1.095),ncol=len(series),frameon=False)
names=load('validation.json')['checks']
order=sorted(d1,key=lambda k:-d1[k]['macro_f1'])
f,a=fig('D1  /  So sánh trên 820 ảnh Test','Macro-F1 là trung bình F1 của bốn lớp. M2 được chọn từ Validation trước khi mở Test.',15,10)
f.subplots_adjust(left=.265,right=.83,top=.805,bottom=.15)
vals=np.array([100*d1[k]['macro_f1'] for k in order])
y=np.arange(len(order))
a.hlines(y,vals.min()-1,vals,color=pale,lw=6)
a.scatter(vals,y,s=130,c=[orange if k=='M2' else green if k in names else blue for k in order])
for j,k in enumerate(order):
    a.text(vals[j]+.32,j,f'{vals[j]:.2f}',va='center',weight='bold' if k=='M2' else 'normal')
    a.text(1.065,j,str(d1[k]['correct'])+' / 820',transform=a.get_yaxis_transform(),va='center')
a.text(1.065,1.02,'Số đúng',transform=a.transAxes,weight='bold')
a.set(xlim=(vals.min()-.55,vals.max()+1.4),yticks=y,yticklabels=[k+'   '+names.get(k,{}).get('arch','UniRepLKNet-A') for k in order],xlabel='Macro-F1 (%)')
a.invert_yaxis();grid(a,'x')
save(f,'01_models','Trục ngang phóng to. Xanh lục là baseline, xanh lam là các cấu hình UniRep khác, cam là M2. Tất cả chạy cục bộ.')
z=d1['M2']
f,a=fig('M2  /  Ma trận nhầm lẫn trên D1','Hàng là nhãn nguồn, cột là dự đoán. Mỗi ô ghi số ảnh và tỷ lệ theo hàng.',13,9)
cm=np.array(z['matrix'])
p=cm/cm.sum(1)[:,None]
a.imshow(p,cmap=mpl.colors.LinearSegmentedColormap.from_list('tc',['#eef5f4',green]),vmin=0,vmax=1,aspect='auto')
f.subplots_adjust(left=.20,right=.95,bottom=.16)
a.set(xticks=range(4),yticks=range(4),xticklabels=labels,yticklabels=labels,xlabel='Dự đoán',ylabel='Nhãn nguồn')
for i,j in np.ndindex(4,4):
    a.text(j,i,f'{cm[i,j]}\n{pct(p[i,j])}',ha='center',va='center',color='white' if p[i,j]>.6 else orange if cm[i,j] else gray,size=16,weight='bold')
save(f,'02_matrix',f"{z['correct']} đúng và {z['wrong']} sai, gồm cả nhóm UNCERTAIN. Quyết định dựa trên lớp có xác suất lớn nhất.")
f,a=fig('M2  /  Kết quả từng lớp trên D1','Các chỉ số tính trên toàn bộ Test, trước khi lọc theo ngưỡng tin cậy.',16)
grouped(a,[f'{n}\n(n = {v})' for n,v in zip(labels,z['support'])],[(k,z[k.lower()],c) for k,c in zip(['Precision','Recall','F1'],[blue,green,orange])])
save(f,'03_classes','Precision tính theo lớp dự đoán. Recall tính theo lớp thật. F1 là trung bình điều hòa của hai chỉ số.')
f,axes=fig('M2  /  Độ tin cậy trước và sau hiệu chỉnh','D1 Test · 10 khoảng bằng nhau. Kích thước điểm tăng theo số ảnh. Khoảng trống không có mẫu.',15,8.5,2)
for a,(title,stats),col in zip(axes,m['calibration'].items(),[blue,green]):
    a.plot([0,1],[0,1],ls='--',color=gray)
    for b in stats['bins']:
        if b['n']:
            x=b['confidence'];v=b['accuracy']
            a.vlines(x,x,v,color=orange,lw=2)
            a.scatter(x,v,s=65+1.2*b['n'],c=col,alpha=.85,edgecolors='white')
    a.set(xlim=(0,1.06),ylim=(0,1.08),xlabel='Confidence trung bình',ylabel='Tỷ lệ đúng')
    a.set_title(('Trước' if title=='before' else 'Sau')+f"   ·   ECE {stats['ece']:.4f}",size=15)
    a.text(.05,.06,f"NLL {stats['nll']:.4f}   ·   Brier {stats['brier']:.4f}",transform=a.transAxes,backgroundcolor='white')
    grid(a,'both')
save(f,'04_calibration','Đường đứt biểu diễn hiệu chỉnh lý tưởng. T = 0,45829121664014927 đã được ấn định từ tập cal, không khớp lại trên Test.')
keys=[k for k in d2 if k in d1]
f,a=fig('D1 và D2  /  Khác biệt giữa hai nguồn đánh giá','So cùng cấu hình trên Test nội bộ và tập ngoài. Mỗi lớp D2 có 5 ảnh A và 5 ảnh PlantDoc.',14)
grouped(a,[k+' · '+l for k in keys for l in ['Accuracy','Macro-F1']],[(n,[d[k][metric] for k in keys for metric in ['accuracy','macro_f1']],col) for d,n,col in [(d1,'D1 · 820 ảnh',blue),(d2,'D2 · 40 ảnh',orange)]])
save(f,'05_external','D2 có cỡ mẫu nhỏ và nhãn quy đổi từ nguồn công khai. Chênh lệch không tách riêng được ảnh hưởng từng yếu tố.')
f,a=fig('D3  /  Tỷ lệ chấp nhận nhầm ngoài phạm vi','M2 trả OK khi confidence ≥ 0,55. Toàn bộ 40 ảnh đều nằm ngoài bốn lớp mục tiêu.')
f.subplots_adjust(left=.245)
for i,(k,l) in enumerate([('all','Tất cả'),('other_tomato_disease','Bệnh cà chua khác'),('other_species','Lá loài khác'),('non_leaf_object','Đồ vật')]):
    q=d3[k];v=q['false_accept_rate']*100
    a.barh(i,100,color=pale,height=.55)
    a.barh(i,v,color=orange,height=.55)
    a.text(102,i,f"{q['false_accept']}/{q['n_valid']}  ·  {pct(v/100)}",va='center',weight='bold')
    a.text(-2,i,l,ha='right',va='center')
a.set(xlim=(0,126),xticks=range(0,101,20),yticks=[],xlabel='Tỷ lệ OK (%)')
a.invert_yaxis();grid(a,'x')
save(f,'06_scope','Cam là OK. Phần còn lại là UNCERTAIN, cần xem xét. Không tính độ chính xác bốn lớp trên D3.')
rr=read('D4_ROI_RESULTS.csv')
f,a=fig('D4  /  Cùng ảnh, khác vùng đầu vào',f"{d4['changed_count']}/14 cặp đổi lớp dự đoán. Điểm nối ngang cùng một mã ảnh cha.",15,10)
f.subplots_adjust(top=.795,left=.125,right=.69,bottom=.115)
for j,r in enumerate(rr):
    x,y=[float(r[k+'_confidence']) for k in ['original','roi']]
    a.plot([x,y],[j,j],c=gray)
    a.scatter(x,j,c=blue,s=105,label='Ảnh gốc' if not j else None)
    a.scatter(y,j,c=orange,marker='D',s=48,label='ROI' if not j else None)
    a.text(1.04,j,r['original_class']+' → '+r['roi_class'],va='center',transform=a.get_yaxis_transform(),color=orange if r['changed']=='True' else gray)
a.axvline(.55,ls='--',c=green,label='Ngưỡng 0,55')
a.set(xlim=(.23,1.03),yticks=range(14),yticklabels=[r['parent_id'] for r in rr],xlabel='Confidence')
a.invert_yaxis();grid(a,'x');a.legend(loc='upper center',bbox_to_anchor=(.5,1.10),ncol=3,frameon=False)
save(f,'07_roi','UNVERIFIED · 14 ảnh không nhất thiết là 14 lá độc lập. Confidence tăng không xác nhận dự đoán chính xác hơn.')
errors=read('ERRORS.csv')[:6]
f,axes=plt.subplots(2,3,figsize=(15,10))
f.subplots_adjust(top=.81,bottom=.135,hspace=.52,wspace=.18)
f.text(.04,.925,'M2  /  Ví dụ dự đoán sai trên D1',size=23,weight='bold')
f.text(.04,.865,'Ưu tiên hai chiều Early Blight và Late Blight, sau đó theo confidence giảm dần. Mã E tra trong ERRORS.csv.',size=13,color=gray)
truth={r['sample_id']:r for r in csv.DictReader((R/'TC09/work/split.csv').open(encoding='utf-8-sig')) if r['split']=='test'}
for j,a in enumerate(axes.flat):
    a.axis('off')
    if j>=len(errors):continue
    r=errors[j];i=r['sample_id'];path=R/'tc09_local/d1/tomatocare_data'/i
    assert hashlib.sha256(path.read_bytes()).hexdigest()==truth[i]['sha256']
    with Image.open(path) as im:a.imshow(im)
    a.text(.5,-.045,f"E{j+1:02}  ·  {labels[int(r['y_true'])]} → {labels[int(r['y_pred'])]}",ha='center',va='top',transform=a.transAxes,size=13,weight='bold')
    a.text(.5,-.175,r['status']+'   '+f"{100*float(r['confidence']):.2f}%".replace('.',','),ha='center',va='top',transform=a.transAxes,color=orange)
save(f,'08_errors','D1 TomatoCare 4 classes · Thanh Hai Nguyễn / PlantVillage · CC BY-NC-SA 4.0 · Bố cục minh họa phục vụ học tập.')
print('8 figures ready')
