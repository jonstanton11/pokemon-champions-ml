"""Regenera las 11 figuras vectoriales del informe con Seaborn 0.13+.

Los valores son los resultados ya documentados en el informe y el notebook
Pokémon Champions (30-10-2026). Esta rutina solo cambia las visualizaciones;
no reentrena ni modifica métricas o información del informe.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import seaborn as sns

OUT = Path(__file__).resolve().parent / 'figuras'
OUT.mkdir(exist_ok=True)
NAVY = '#142F44'
INK = '#203C50'
MUTED = '#657889'
GRID = '#E8EDF2'
TEAL = '#008E83'
BLUE = '#3077AA'
CORAL = '#E37968'
PURPLE = '#8A70B6'
GOLD = '#D4A143'
LIGHT = '#AFC4D2'
ICE = '#E7F2F5'

sns.set_theme(context='paper',style='whitegrid',font='DejaVu Sans',font_scale=1.03,
              rc={'figure.facecolor':'white', 'axes.facecolor':'white', 'savefig.facecolor':'white',
                  'axes.edgecolor':'white','grid.color':GRID,'grid.linewidth':0.8,
                  'axes.labelcolor':MUTED,'text.color':NAVY,'xtick.color':MUTED,'ytick.color':INK,
                  'axes.titlesize':11,'axes.labelsize':9,'xtick.labelsize':9,'ytick.labelsize':9,
                  'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.right':False,
                  'axes.spines.top':False})

def clean(ax, gridaxis='x'):
    sns.despine(ax=ax,left=True,bottom=True)
    ax.tick_params(axis='both',length=0,pad=5)
    ax.grid(False)
    if gridaxis:
        ax.grid(axis=gridaxis, color=GRID,linewidth=.9,zorder=0)
        ax.set_axisbelow(True)

def save(fig, name):
    fig.savefig(OUT / f'{name}.pdf', format='pdf', bbox_inches='tight',pad_inches=.13)
    plt.close(fig)

# 01. Nº combates: barras horizontales con sombreado por regulación
regs=['M-B','M-A','M-C','Sin regulación']
vol=[95055,66741,40546,3441]
df=pd.DataFrame({'Regulación':regs,'Combates':vol})
fig,ax=plt.subplots(figsize=(5.65,3.55))
sns.barplot(data=df,x='Combates',y='Regulación',hue='Regulación',order=regs,
            palette={'M-B':TEAL,'M-A':BLUE,'M-C':PURPLE,'Sin regulación':LIGHT},
            saturation=1,legend=False,ax=ax)
ax.set_xlim(0,116000);ax.set_xticks([0,25000,50000,75000,100000],['0','25 mil','50 mil','75 mil','100 mil'])
ax.set_xlabel('');ax.set_ylabel('')
for i,n in enumerate(vol): ax.text(n+1600,i,f'{n:,}'.replace(',','.'),va='center',fontsize=9.8,fontweight='bold',color=NAVY)
clean(ax);fig.tight_layout(pad=.2);save(fig,'01_volumen_regulacion')

# 02. Uso de especies en M-C: dot plot ordenado (Seaborn + regla)
sp=['Rillaboom','Sneasler','Incineroar','Garchomp','Raichu','Gholdengo']
share=[47.55,37.80,33.95,26.59,24.61,21.85]
fig,ax=plt.subplots(figsize=(5.65,3.6))
for i,x in enumerate(share):
    ax.plot([0,x],[i,i],lw=3.6,color=ICE,zorder=1,solid_capstyle='round')
sns.scatterplot(x=share,y=sp,hue=sp,palette={p:(TEAL if j==0 else BLUE) for j,p in enumerate(sp)},
                s=145,linewidth=1.4,edgecolor='white',legend=False,ax=ax,zorder=3)
ax.set_xlim(0,59);ax.set_xticks([0,20,40,60],['0 %','20 %','40 %','60 %'])
ax.set_ylabel('');ax.set_xlabel('')
for i,x in enumerate(share): ax.text(x+1.45,i,f'{x:.1f} %',va='center',color=NAVY,fontsize=9.2,fontweight='bold')
clean(ax);fig.tight_layout(pad=.25);save(fig,'02_especies_frecuentes')

# 03. Flujo de modelado: diagrama (Seaborn configura paleta y tipografía)
fig,ax=plt.subplots(figsize=(11.1,1.5));ax.set(xlim=(0,11.1),ylim=(0,1.5));ax.axis('off')
steps=[('01','Datos','Combates + equipos'),('02','Variables','Sets + sinergias'),('03','Corte temporal','Train → validación → test'),('04','Modelos','Logística · árbol · LGBM'),('05','Evaluación','Accuracy · AUC · errores')]
xs=[0.025,2.25,4.48,6.71,8.94];w=2.03
for j,((n,t,sub),x) in enumerate(zip(steps,xs)):
    fc=('#E8F5F2' if j in (2,4) else '#EEF4F9')
    rect=FancyBboxPatch((x,.22),w,1.04,boxstyle='round,pad=0.025,rounding_size=.09',
                        lw=1.0,ec='#DCE9EF',fc=fc)
    ax.add_patch(rect)
    ax.text(x+.13,1.015,n,fontsize=9.5,fontweight='bold',color=TEAL if j in (2,4) else BLUE)
    ax.text(x+.13,.742,t,fontsize=10,fontweight='bold',color=NAVY)
    ax.text(x+.13,.44,sub,fontsize=7.6,color=MUTED)
    if j<4:
        ax.add_patch(FancyArrowPatch((x+w+.02,.75),(xs[j+1]-.05,.75),arrowstyle='-|>',
                                    mutation_scale=11,lw=1.8,color=TEAL))
save(fig,'03_flujo')

# 04. Modelos: barras horizontales; baseline 50 % y destaque del mejor
models=['Solo especies','Equipos completos','Equipos + parejas','LightGBM','LightGBM + clúster','Logística optimizada']
acc=[54.83,57.05,57.29,55.98,56.02,57.85]
model_palette={m:(TEAL if m=='Logística optimizada' else (PURPLE if 'LightGBM' in m else (LIGHT if m=='Solo especies' else BLUE))) for m in models}
fig,ax=plt.subplots(figsize=(5.75,3.25))
sns.barplot(x=acc,y=models,order=models,hue=models,palette=model_palette,legend=False,ax=ax,saturation=.98)
ax.axvline(50,lw=1.1,ls='--',color=MUTED,alpha=.8)
ax.set_xlim(49,63);ax.set_xticks([50,52,54,56,58,60],['50','52','54','56','58','60 %']);ax.set_xlabel('');ax.set_ylabel('')
for i,x in enumerate(acc): ax.text(x+.17,i,f'{x:.2f} %',fontsize=9.1,va='center',fontweight='bold',color=NAVY)
clean(ax);fig.tight_layout(pad=.2);save(fig,'04_accuracy_modelos')

# 05. Heatmap de rendimiento: AUC y Log Loss comparados en la misma escala visual
auc=[.5668,.6023,.6029,.5842,.5845,.6131]
loss=[.6902,.6862,.6905,.6831,.6829,.6723]
short=['Especies','Completos','+ parejas','LightGBM','+ clúster','Optimizada']
# Tonalidad = calidad relativa dentro de cada métrica (no el valor numérico bruto).
# Valores de celda = valores reales y no normalizados.
colorscale=pd.DataFrame({
    'ROC-AUC ↑':(np.array(auc)-.55)/(.62-.55),
    'Log Loss ↓':(.70-np.array(loss))/(.70-.67)}, index=short)
colorscale=colorscale.clip(lower=0,upper=1)
fig,ax=plt.subplots(figsize=(5.65,3.45))
sns.heatmap(colorscale,ax=ax,cmap=sns.light_palette(TEAL,as_cmap=True),vmin=0,vmax=1,
            linewidths=3,linecolor='white',cbar=False,annot=False)
for i in range(len(short)):
    for j,v in enumerate((auc[i],loss[i])):
        light=colorscale.iloc[i,j]>.53
        ax.text(j+.5,i+.5,f'{v:.4f}',ha='center',va='center',fontsize=10.1,
                fontweight='bold',color='white' if light else NAVY)
ax.set_xticklabels(['ROC-AUC  ↑','Log Loss  ↓'],rotation=0,fontsize=9,fontweight='bold')
ax.set_yticklabels(short,rotation=0,fontsize=9)
ax.set_xlabel('');ax.set_ylabel('');ax.tick_params(length=0,pad=6)
fig.tight_layout(pad=.1);save(fig,'05_auc_loss')

# 06. Desglose visual de la información utilizada: matriz de características
# No se representan valores ausentes; el foco está en la evolución del modelo.
classes=['Especies','Objetos','Habilidades','Movimientos','Naturalezas','Parejas','Cruces rivales']
rows=['Solo especies','Equipos completos','Optimizado']
use=pd.DataFrame([
    [1,0,0,0,0,0,0],
    [1,1,1,1,1,0,0],
    [1,1,1,1,1,1,1],
],columns=classes,index=rows)
fig,ax=plt.subplots(figsize=(7.0,3.65))
palette=sns.color_palette(['#F0F4F6',TEAL])
sns.heatmap(use,cmap=matplotlib.colors.ListedColormap(palette),cbar=False,
            linewidths=3,linecolor='white',vmin=0,vmax=1,ax=ax,annot=False)
for i,row in enumerate(rows):
    for j,col in enumerate(classes):
        enabled=bool(use.iloc[i,j])
        ax.text(j+.5,i+.5,'✓' if enabled else '—',ha='center',va='center',
                fontsize=15,fontweight='bold',color='white' if enabled else '#A5B5C0')
ax.set_yticklabels(rows,rotation=0,fontsize=9,weight='semibold')
ax.set_xticklabels(['Especie','Objeto','Habilidad','Movim.','Naturaleza','Parejas','Cruces\nrivales'],
                   rotation=0,fontsize=7.7)
ax.set_xlabel('');ax.set_ylabel('');ax.tick_params(axis='both',length=0,pad=7)
fig.tight_layout(pad=.25);save(fig,'06_variables_por_modelo')

# 07. Evolución de la Accuracy entre regulaciones por modelo: líneas, no barras comparables
reg=['M-A','M-B','M-C']
arr=np.array([[55.24,57.61,58.86],[54.77,56.83,57.64],[54.27,56.62,56.58]])
df=pd.DataFrame([{'Regulación':r,'Modelo':m,'Accuracy':arr[i,j]}
                 for i,r in enumerate(reg) for j,m in enumerate(['Solo especies','Equipos completos','Optimizada'])])
fig,ax=plt.subplots(figsize=(5.75,3.8))
colors={'Solo especies':LIGHT,'Equipos completos':BLUE,'Optimizada':TEAL}
sns.lineplot(data=df,x='Regulación',y='Accuracy',hue='Modelo',style='Modelo',markers=True,dashes=False,
             palette=colors,markersize=9.5,linewidth=2.5,ax=ax)
ax.set_ylim(52.7,61.1);ax.set_yticks([54,56,58,60],['54 %','56 %','58 %','60 %']);ax.set_ylabel('');ax.set_xlabel('')
for (r,m,v) in df.itertuples(index=False,name=None):
    ax.annotate(f'{v:.1f}',(r,v),xytext=(1,7 if m=='Optimizada' else -12 if m=='Solo especies' else 5),
                textcoords='offset points',ha='center',fontsize=7.7,color=colors[m],fontweight='bold')
ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.48,1.24),fontsize=7.5,frameon=False,
          handlelength=1.4,columnspacing=.7,title=None)
clean(ax,'y');fig.subplots_adjust(left=.12,right=.98,bottom=.13,top=.79);save(fig,'07_accuracy_regulaciones')

# 08. Heatmap de ganancia relativa (los mismos valores antes apilados)
raw={
'M-A':{'Habilidad + mov.':6161.43,'Movimiento':4849.71,'Objeto':4542.59,'Especie + mov.':3643.14,'Pareja especies':2290.38,'Táctica':1792.78,'Resto':801.85+511.82+410.99+259.03+183.05+124.07+28.46},
'M-B':{'Habilidad + mov.':9659.40,'Movimiento':4344.57,'Objeto':2842.13,'Especie + mov.':3154.77,'Pareja especies':2323.30,'Táctica':2731.28,'Resto':2485.48+2053.58+1736.35+688.06+505.48+372.24+360.07+231.29},
'M-C':{'Habilidad + mov.':1453.36,'Movimiento':2499.79,'Objeto':253.11,'Especie + mov.':1235.55,'Pareja especies':1029.82,'Táctica':1532.01,'Resto':655.95+456.20+215.13+203.95+179.96+119.71+90.07+78.09}}
ks=['Habilidad + mov.','Movimiento','Objeto','Especie + mov.','Pareja especies','Táctica','Resto']
mat=pd.DataFrame({r:{k:100*raw[r][k]/sum(raw[r].values()) for k in ks} for r in reg}).T[ks]
fig,ax=plt.subplots(figsize=(8.9,3.3))
cm=sns.blend_palette(['#EDF4F6','#C6E5E0','#76BCB3',TEAL],as_cmap=True)
sns.heatmap(mat,cmap=cm,annot=mat.map(lambda x:f'{x:.1f}%'),fmt='',linecolor='white',linewidths=2.4,
            cbar=False,vmin=0,vmax=max(30,mat.to_numpy().max()),ax=ax,annot_kws={'fontsize':9,'fontweight':'semibold'})
ax.set_xlabel('');ax.set_ylabel('');ax.set_xticklabels(['Habilidad\n+ movimiento','Movimiento','Objeto',
   'Especie\n+ movimiento','Parejas\nde especies','Táctica','Otros'],rotation=0,fontsize=8.2)
ax.set_yticklabels(reg,rotation=0,fontsize=9.5,fontweight='bold')
ax.tick_params(length=0,pad=6)
fig.tight_layout(pad=.3);save(fig,'08_importancia_grupos')

# 09. Calidad por confianza: combinación de línea Seaborn y volumen en las etiquetas
bins=['50–52','52–55','55–60','60–65','65–70']
win=[51.75,55.62,60.74,68.44,84.03]
counts=[15642,15144,9570,1803,119]
dfc=pd.DataFrame({'Intervalo':bins,'Aciertos':win,'N':counts})
fig,ax=plt.subplots(figsize=(5.7,2.75))
sns.lineplot(data=dfc,x='Intervalo',y='Aciertos',color=TEAL,linewidth=3,marker='o',markersize=9.5,ax=ax)
ax.fill_between(np.arange(5),50,np.array(win),alpha=.12,color=TEAL)
ax.set_ylim(45,96);ax.set_yticks([50,60,70,80,90],['50 %','60 %','70 %','80 %','90 %'])
ax.set_xticks(range(5),[f'{b}\nn={n:,}'.replace(',','.') for b,n in zip(bins,counts)],fontsize=7.8)
ax.set_xlabel('Confianza del modelo (%)',labelpad=7);ax.set_ylabel('')
for i,v in enumerate(win): ax.annotate(f'{v:.1f} %',(i,v),xytext=(0,9),textcoords='offset points',
                                        ha='center',fontsize=9,fontweight='bold',color=NAVY)
clean(ax,'y');fig.tight_layout(pad=.4);save(fig,'09_confianza_lightgbm')

# 10. IC bootstrap por torneo: dot-whisker
mean=[.863,.807,-.522];low=[.286,.171,-1.643];high=[1.521,1.471,.432]
fig,ax=plt.subplots(figsize=(5.65,2.45))
ax.axvspan(-2.5,0,color='#FFF1EE',zorder=0,alpha=.6)
ax.axvline(0,color=MUTED,ls='--',lw=1.2)
for i,(m,lo,hi) in enumerate(zip(mean,low,high)):
    c=CORAL if i==2 else TEAL
    ax.plot([lo,hi],[i,i],lw=4,color=c,alpha=.7,solid_capstyle='round')
    ax.plot([lo,lo],[i-.08,i+.08],lw=2,color=c)
    ax.plot([hi,hi],[i-.08,i+.08],lw=2,color=c)
sns.scatterplot(x=mean,y=reg,hue=reg,palette={'M-A':TEAL,'M-B':TEAL,'M-C':CORAL},s=140,
                legend=False,ax=ax,edgecolor='white',linewidth=1.3,zorder=3)
ax.invert_yaxis();ax.set(xlim=(-2.15,2.65),ylim=(2.55,-.55));ax.set_xticks([-2,-1,0,1,2],['−2','−1','0','+1','+2 pp']);ax.set_xlabel('');ax.set_ylabel('')
for i,(m,hi) in enumerate(zip(mean,high)): ax.text(hi+.13,i,f'{m:+.2f} pp',fontsize=9,fontweight='bold',va='center',color=NAVY)
clean(ax);fig.tight_layout(pad=.25);save(fig,'10_bootstrap_torneos')

# 11. Similaridad de especies entre equipos y errores
same=['0–2 especies compartidas','3–6 especies compartidas']
values=[56.39,53.04]
counts=[37062,5222]
fig,ax=plt.subplots(figsize=(7.55,1.85))
sns.barplot(x=values,y=same,hue=same,palette={same[0]:TEAL,same[1]:CORAL},legend=False,ax=ax,saturation=1)
ax.set_xlim(49.4,72.1);ax.set_xticks([50,55,60,65,70],['50','55','60','65','70 %']);ax.set_xlabel('');ax.set_ylabel('')
ax.axvline(50,color=MUTED,ls='--',lw=1.0)
for i,(v,n) in enumerate(zip(values,counts)):
    ax.text(v+.25,i,f'{v:.2f} %  ·  {n:,} combates'.replace(',','.'),va='center',fontsize=9.6,fontweight='bold',color=NAVY)
clean(ax);fig.tight_layout(pad=.22);save(fig,'11_equipos_similares')

print('Gráficos PDF generados con Seaborn:',len(list(OUT.glob('*.pdf'))))
