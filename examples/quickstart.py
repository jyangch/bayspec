import numpy as np

from bayspec import BayesInfer, Data, DataUnit, Plot
from bayspec.model.local import cpl

savepath = './quickstart'

me = DataUnit(
    src='./data/quickstart/me.src',
    bkg='./data/quickstart/me.bkg',
    rsp='./data/quickstart/me.rsp',
    notc=[8, 900],
    stat='pgstat',
    rebn={'min_sigma': 3, 'max_bin': 20},
)

he = DataUnit(
    src='./data/quickstart/he.src',
    bkg='./data/quickstart/he.bkg',
    rsp='./data/quickstart/he.rsp',
    notc=[300, 38000],
    stat='pgstat',
    rebn={'min_sigma': 3, 'max_bin': 20},
)

data = Data([('ME', me), ('HE', he)])
data.save(savepath)
print(data)

model = cpl()
model.save(savepath)
print(model)

infer = BayesInfer([(data, model)])
infer.save(savepath)
print(infer)

post = infer.multinest(nlive=400, resume=True, savepath=savepath)
post.save(savepath)
print(post)

fig = Plot.infer(post, style='CE', ploter='plotly')
fig.save(f'{savepath}/ctsspec')

fig = Plot.infer(post, style='CE', ploter='matplotlib')
fig.save(f'{savepath}/ctsspec')

fig = Plot.infer(post, style='NE', ploter='plotly')
fig.save(f'{savepath}/phtspec')

fig = Plot.infer(post, style='NE', ploter='matplotlib')
fig.save(f'{savepath}/phtspec')

fig = Plot.infer(post, style='Fv', ploter='plotly')
fig.save(f'{savepath}/flxspec')

fig = Plot.infer(post, style='Fv', ploter='matplotlib')
fig.save(f'{savepath}/flxspec')

fig = Plot.infer(post, style='vFv', ploter='plotly')
fig.save(f'{savepath}/ergspec')

fig = Plot.infer(post, style='vFv', ploter='matplotlib')
fig.save(f'{savepath}/ergspec')

fig = Plot.post_corner(post, ploter='plotly')
fig.save(f'{savepath}/corner')

fig = Plot.post_corner(post, ploter='cornerpy')
fig.save(f'{savepath}/corner')

earr = np.logspace(1, 3, 100)
modelplot = Plot.model(ploter='plotly', style='vFv', post=True)
modelplot.add_model(model, E=earr)
fig = modelplot.get_fig()
fig.save(f'{savepath}/model')

earr = np.logspace(1, 3, 100)
modelplot = Plot.model(ploter='matplotlib', style='vFv', post=True)
modelplot.add_model(model, E=earr)
fig = modelplot.get_fig()
fig.save(f'{savepath}/model')
