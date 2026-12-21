from data.data_loader import loaders,ROOT
if __name__=="__main__":
    classes,ls=loaders(ROOT/"dataset"); print(classes,[len(x.dataset) for x in ls]); print(next(iter(ls[0]))[0].shape)
