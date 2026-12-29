import sys; sys.path.insert(0,'@TOOLS@'); import ls_pool as Q
R='@REF@/ref/VISE/scripts'; tt=Q.tools(R); ks=lambda d:set().union(*(set(tt.read_pool_directory(f'{d}/ttdb_props_{i}_3.ttpf')['keys']) for i in range(4))); a,b=ks('@GAME_MODS@/plugins/ls_textures'),ks('tex/packs6'); print('installed',len(a),'new',len(b),'LOST',len(a-b),'added',len(b-a)); assert not a-b
