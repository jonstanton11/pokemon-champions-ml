"""Análisis reproducible de Pokémon Champions M-C para ampliar informe LaTeX.

Uso: python informe/analisis_mc_seaborn.py [DIRECTORIO_DATOS] [DIRECTORIO_INFORME]
Por defecto lee ../datos_limitless y escribe en la carpeta de este script.
Requiere combates.csv, participaciones.csv y pokemon_equipos.csv.
Los porcentajes de victoria corresponden a combates completos y no son efectos causales.
"""
from pathlib import Path
import sys,itertools, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

AQUI=Path(__file__).resolve().parent
D=Path(sys.argv[1]) if len(sys.argv)>1 else AQUI.parent/'datos_limitless'
R=Path(sys.argv[2]) if len(sys.argv)>2 else AQUI
F=R/'figuras';F.mkdir(parents=True,exist_ok=True)

b=pd.read_csv(D/'combates.csv',usecols=['id_partida','id_evento','fecha','regulacion','id_jugador_1','id_jugador_2','ganador_id','empate'], low_memory=False)
p=pd.read_csv(D/'participaciones.csv',usecols=['id_evento','id_jugador']+[f'pokemon_{i}' for i in range(1,7)],low_memory=False).drop_duplicates(['id_evento','id_jugador'])
s=pd.read_csv(D/'pokemon_equipos.csv',usecols=['id_evento','id_jugador','slot','pokemon','objeto','habilidad','naturaleza']+[f'movimiento_{i}' for i in range(1,5)],low_memory=False).drop_duplicates(['id_evento','id_jugador','slot'])
b=b[(b.regulacion=='M-C') & (b.empate==0)& b.ganador_id.notna() & b.id_jugador_1.notna() & b.id_jugador_2.notna()].copy()
b=b[b.ganador_id.isin(pd.concat([b.id_jugador_1,b.id_jugador_2]).unique())] # sanity guard
q=b[['id_partida','id_evento','fecha','ganador_id','id_jugador_1','id_jugador_2']]
left=pd.concat([q.rename(columns={'id_jugador_1':'id_jugador'}).drop(columns=['id_jugador_2']),q.rename(columns={'id_jugador_2':'id_jugador'}).drop(columns=['id_jugador_1'])],ignore_index=True)
left['win']=(left.id_jugador==left.ganador_id).astype('int8')
cols=[f'pokemon_{i}' for i in range(1,7)]
left=left.merge(p,on=['id_evento','id_jugador'],how='inner',validate='many_to_one').dropna(subset=cols)
left=left[left[cols].nunique(axis=1)==6].copy()
vc=left.groupby('id_partida').agg(teams=('id_jugador','size'),wins=('win','sum'))
left=left[left.id_partida.isin(vc[(vc.teams==2)&(vc.wins==1)].index)].copy()
team_c=left[['id_evento','id_jugador']+cols].drop_duplicates(['id_evento','id_jugador'])
used_teams=team_c[cols].stack().value_counts()
m=left[['id_partida','id_evento','id_jugador','fecha','win']+cols].melt(id_vars=['id_partida','id_evento','id_jugador','fecha','win'],value_name='pokemon').drop(columns='variable')
g=m.groupby('pokemon').agg(matches=('win','size'),wins=('win','sum')).reset_index()
g['wr']=g.wins*100/g.matches
g['n_teams']=g.pokemon.map(used_teams).fillna(0).astype('int64')
g['usage']=g.n_teams/len(team_c)*100
pairs=[]
for record in left.itertuples(index=False):
 mons=sorted({getattr(record,c) for c in cols})
 pairs.extend((a,z,record.win) for a,z in itertools.combinations(mons,2))
pr=pd.DataFrame(pairs,columns=['a','b','win'])
ps=pr.groupby(['a','b']).agg(matches=('win','size'),wins=('win','sum')).reset_index()
ps['wr']=ps.wins*100/ps.matches

# los sets se relacionan a su equipo y a cada partido del equipo.
t=left[['id_partida','id_evento','id_jugador','win']].merge(s,on=['id_evento','id_jugador'],how='inner',validate='many_to_many')
t['moves_key']=t[[f'movimiento_{i}' for i in range(1,5)]].fillna('').apply(lambda r:' | '.join(sorted(str(x).strip() for x in r if x and str(x).strip())),axis=1)
t=t.dropna(subset=['pokemon','objeto','habilidad','naturaleza'])
setkey=['pokemon','objeto','habilidad','naturaleza','moves_key']
sg=t.groupby(setkey,dropna=False).agg(matches=('win','size'),wins=('win','sum')).reset_index()
sg['wr']=100*sg.wins/sg.matches
names=['Rillaboom','Sneasler','Kingambit','Charizard','Eternal Flower Floette']
chosen=[]
for name in names:
 cand=sg[(sg.pokemon==name)&(sg.matches>=900)].sort_values(['wr','matches'],ascending=False)
 if cand.empty: raise ValueError(f'No set sufficiently frequent for {name}')
 chosen.append(cand.iloc[0].to_dict())

NAVY='#142F44';MUTED='#637989';GRID='#E6EEF1';TEAL='#008F83';BLUE='#387CAB';CORAL='#DB7666';PURPLE='#8F76B6';GOLD='#D3A03F';LIGHT='#B5CBD4'
sns.set_theme(context='paper',style='whitegrid',font='DejaVu Sans',font_scale=1.03,rc={'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','axes.edgecolor':'white','grid.color':GRID,'axes.labelcolor':MUTED,'text.color':NAVY,'xtick.color':MUTED,'ytick.color':NAVY,'pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False})
def clean(ax,axis='x'):
 sns.despine(ax=ax,left=True,bottom=True);ax.grid(False);ax.grid(axis=axis,color=GRID,linewidth=.75);ax.set_axisbelow(True);ax.tick_params(length=0,pad=5)
def save(fig,name):
 fig.savefig(F/name,format='pdf',bbox_inches='tight',pad_inches=.12);plt.close(fig)

# 02. Gráfico original de portada, actualizado para la misma cohorte de equipos M-C.
cover=g.nlargest(6,'usage').sort_values('usage')
fig,ax=plt.subplots(figsize=(5.65,3.6))
for i,r in enumerate(cover.itertuples()):
 ax.plot([0,r.usage],[i,i],lw=3.6,color='#E7F2F5',zorder=1,solid_capstyle='round')
sns.scatterplot(data=cover,x='usage',y='pokemon',hue='pokemon',palette={z:(TEAL if z=='Rillaboom' else BLUE) for z in cover.pokemon},s=145,linewidth=1.3,edgecolor='white',legend=False,ax=ax,zorder=3)
ax.set_xlim(0,59);ax.set_xticks([0,20,40,60],['0 %','20 %','40 %','60 %']);ax.set(xlabel='',ylabel='')
for i,r in enumerate(cover.itertuples()): ax.text(r.usage+1.45,i,f'{r.usage:.1f} %',va='center',color=NAVY,fontsize=9.2,fontweight='bold')
clean(ax);fig.tight_layout(pad=.25);save(fig,'02_especies_frecuentes.pdf')

# 12 uso
pop=g.nlargest(8,'usage').sort_values('usage')
fig,ax=plt.subplots(figsize=(5.8,4.25))
sns.barplot(data=pop,x='usage',y='pokemon',hue='pokemon',palette={z:(TEAL if z=='Rillaboom' else BLUE) for z in pop.pokemon},legend=False,ax=ax,order=pop.pokemon)
ax.set(xlabel='',ylabel='',xlim=(0,58));ax.set_xticks([0,15,30,45],['0 %','15 %','30 %','45 %'])
for i,row in enumerate(pop.itertuples()):ax.text(row.usage+.6,i,f'{row.usage:.1f} %',va='center',fontsize=9.0,fontweight='bold',color=NAVY)
clean(ax);fig.tight_layout(pad=.25);save(fig,'12_mc_uso.pdf')

# 13 más victorias a partir de 2500 apariciones
high=g[g.matches>=2500].nlargest(8,'wr').sort_values('wr')
fig,ax=plt.subplots(figsize=(6.0,4.25))
for y,row in enumerate(high.itertuples()): ax.plot([50,row.wr],[y,y],color='#D8EAE8',lw=6,solid_capstyle='round',zorder=1)
sns.scatterplot(data=high,x='wr',y='pokemon',hue='pokemon',palette={z:(TEAL if z=='Annihilape' else PURPLE) for z in high.pokemon},s=165,linewidth=1.3,edgecolor='white',legend=False,ax=ax,zorder=4)
ax.axvline(50,ls='--',color=MUTED,lw=1)
ax.set_xlim(48,60.8);ax.set_xticks([50,53,56,59],['50 %','53 %','56 %','59 %']);ax.set(xlabel='',ylabel='')
for y,row in enumerate(high.itertuples()):ax.text(row.wr+.25,y,f'{row.wr:.1f} %  ·  {row.matches:,}'.replace(',','.'),va='center',fontsize=8.1,fontweight='bold',color=NAVY)
clean(ax);fig.tight_layout(pad=.25);save(fig,'13_mc_victorias.pdf')

# 14 popularidad y éxito; >= 1000 partidas, puntos dimensionados por su uso
scatter=g[g.matches>=1000].copy()
fig,ax=plt.subplots(figsize=(10.7,3.7))
sns.scatterplot(data=scatter,x='usage',y='wr',size='matches',sizes=(28,370),color=BLUE,alpha=.56,edgecolor='white',linewidth=.7,legend=False,ax=ax)
ax.axhline(50,color=MUTED,ls='--',lw=1)
annot={'Rillaboom':(8,-14),'Annihilape':(9,-14),'Eternal Flower Floette':(7,7),'Kingambit':(8,8),'Charizard':(9,-14),'Sneasler':(8,9),'Basculegion ♀':(8,10)}
for name,(dx,dy) in annot.items():
 point=scatter[scatter.pokemon==name]
 if point.empty:continue
 r=point.iloc[0]
 ax.annotate(name,(r.usage,r.wr),xytext=(dx,dy),textcoords='offset points',fontsize=8,color=NAVY,arrowprops={'arrowstyle':'-','color':LIGHT,'lw':.9},ha='left')
ax.set(xlabel='Porcentaje de equipos que lo llevan',ylabel='Victorias del equipo (%)',xlim=(0,51),ylim=(43,58))
ax.set_xticks([0,10,20,30,40,50],[f'{k} %' for k in [0,10,20,30,40,50]])
ax.set_yticks([45,50,55],['45 %','50 %','55 %']);clean(ax,axis='both');fig.tight_layout(pad=.45);save(fig,'14_mc_popularidad_exito.pdf')

# 15 parejas, exigencia de >=1200 partidos
best_pairs=ps[ps.matches>=1200].nlargest(9,'wr').copy().sort_values('wr')
best_pairs['nombre']=(best_pairs.a+' + '+best_pairs.b).str.replace('Eternal Flower Floette','Floette Eterna',regex=False)
fig,ax=plt.subplots(figsize=(7.0,4.4))
sns.barplot(data=best_pairs,y='nombre',x='wr',hue='nombre',palette={name:(TEAL if 'Floette Eterna + Sinistcha'==name else BLUE) for name in best_pairs.nombre},order=best_pairs.nombre,legend=False,ax=ax)
ax.axvline(50,color=MUTED,ls='--',lw=1)
ax.set(xlabel='',ylabel='',xlim=(48,65));ax.set_xticks([50,55,60],['50 %','55 %','60 %'])
for i,row in enumerate(best_pairs.itertuples()):ax.text(row.wr+.22,i,f'{row.wr:.1f} %  ({row.matches:,})'.replace(',','.'),va='center',fontsize=8,color=NAVY)
clean(ax);fig.tight_layout(pad=.3);save(fig,'15_mc_parejas.pdf')

# 16 sets con mínimo 900 partidos en cada variante
sets=pd.DataFrame(chosen).sort_values('wr')
fig,ax=plt.subplots(figsize=(5.4,4.4))
sns.barplot(data=sets,x='wr',y='pokemon',hue='pokemon',palette={z:(TEAL if z=='Sneasler' else PURPLE) for z in sets.pokemon},order=sets.pokemon,legend=False,ax=ax)
ax.axvline(50,color=MUTED,ls='--',lw=1);ax.set(xlabel='',ylabel='',xlim=(49,65));ax.set_xticks([50,55,60],['50 %','55 %','60 %'])
for i,row in enumerate(sets.itertuples()):ax.text(row.wr+.2,i,f'{row.wr:.1f} % · {row.matches:,}'.replace(',','.'),va='center',fontsize=8.8,fontweight='bold',color=NAVY)
clean(ax);fig.tight_layout(pad=.3);save(fig,'16_mc_sets.pdf')

# ficha para LaTeX: TeX escaping for user-derived names
repl={'&':'\\&','%':'\\%','$':'\\$','#':'\\#','_':'\\_','{':'\\{','}':'\\}','~':'\\textasciitilde{}','^':'\\textasciicircum{}'}
def tex(s): return ''.join(repl.get(c,c) for c in str(s))
blocks=[]
for ix,z in enumerate(chosen):
 n=z['pokemon'];moves=z['moves_key'].split(' | ')
 block=rf'''\begin{{minipage}}[t]{{.485\linewidth}}
\begin{{tcolorbox}}[colback=ice,colframe=linecol,boxrule=.5pt,arc=1mm,left=2mm,right=2mm,top=1.5mm,bottom=1.5mm]
{{\small\bfseries\color{{teal}}{tex(n)}}} \hfill {{\small\bfseries {z['wr']:.1f}\,\%}} \\
{{\scriptsize\color{{muted}} {tex(z['objeto'])} · {tex(z['habilidad'])} · {tex(z['naturaleza'])}}} \\
{{\scriptsize {tex(moves[0])} / {tex(moves[1])}}} \\
{{\scriptsize {tex(moves[2])} / {tex(moves[3])}}} \\
{{\tiny\color{{muted}} {format(z['matches'], ',').replace(',', '.')} combates con este set}}
\end{{tcolorbox}}
\end{{minipage}}'''
 blocks.append(block)
joined='\n'.join(block + (r'\hfill' if idx in (0,2) else (r'\par\vspace{2mm}' if idx in (1,3) else '')) for idx,block in enumerate(blocks))
(R/'mc_sets_cards.tex').write_text(joined,encoding='utf-8')

stats={'total_matches':int(left.id_partida.nunique()),'total_team_matches':int(len(left)),'total_teams':int(len(team_c)),'events':int(left.id_evento.nunique()),'date_min':str(left.fecha.min()),'date_max':str(left.fecha.max()),'top_popular':g.sort_values('usage',ascending=False).head(9).to_dict(orient='records'),'top_winners':g[g.matches>=2500].sort_values('wr',ascending=False).head(10).to_dict(orient='records'),'pairs':ps[ps.matches>=1200].sort_values('wr',ascending=False).head(10).to_dict(orient='records'),'sets':chosen}
(R/'mc_stats.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False),encoding='utf-8')
print('STATS:',json.dumps({k:v for k,v in stats.items() if k in ['total_matches','total_team_matches','total_teams','events','date_min','date_max']},ensure_ascii=False))
for z in chosen: print('SET:',z['pokemon'],z['wr'],z['matches'],z['objeto'],z['naturaleza'])
