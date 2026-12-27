# Rebuild the chart from recorded numerical results.
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

base=Path(__file__).parent
d=json.loads((base/'results/demo.json').read_text())
bg='#101722'; fg='#e6edf3'; blue='#76a9ff'; teal='#50d8b2'; gray='#8392a7'
fig,ax=plt.subplots(figsize=(8.0,4.1),dpi=125)
fig.patch.set_facecolor(bg); ax.set_facecolor(bg)
ax.tick_params(colors=fg,labelsize=9)
ax.xaxis.label.set_color(fg); ax.yaxis.label.set_color(fg)
for spine in ax.spines.values(): spine.set_color('#354155')
ax.grid(axis='y',color='#354155',alpha=.5); ax.set_axisbelow(True)

labels=['Historical VaR','Historical ES','Gaussian VaR','Gaussian ES']
v=[100*d[x][y] for x,y in [('historical','var'),('historical','es'),('gaussian','var'),('gaussian','es')]]
ax.bar(labels,v,color=[blue,teal,blue,teal]); ax.set_ylabel('Loss (%)')

ax.set_title('Historical vs Gaussian tail risk',loc='left',color=fg,pad=13,fontsize=14,fontweight='bold')
fig.text(.11,.025,'Synthetic / hypothetical inputs • reproducible experiment',color='#a7b6c8',fontsize=9)
fig.tight_layout(rect=(0,.05,1,1))
fig.savefig(base/'results/figure.png',facecolor=bg)
plt.close(fig)
