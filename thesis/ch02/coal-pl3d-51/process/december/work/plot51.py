"""Render the 51-depth study with one physical width scale and exact front topology."""
from front51 import *
import enlarge
def re(old,new):
    global src
    assert old in src,old
    src=src.replace(old,new)
if __name__=='__main__':
    test='--test' in sys.argv
    key='english51test' if test else 'english51';folder=W/'work'/key
    params=read(folder/'settings.json');assert params['proof']==test
    limit=params['width_limit_mm']
    if 'chart' in sys.argv:
        orig=enlarge.style
        def style(text):
            result=orig(text).replace('of 45 depths','of 51 depths')
            if params['extra1998']:
                start=result.index('    fig.add_artist(Line2D([.738]')
                end=result.index('    cax=fig.add_axes',start)
                result=result[:start]+'''    fig.text(.65,.019,"Pump rates and durations varied by case.",fontsize=11.4,color=INK,ha='left',va='center')
'''+result[end:]
            result=result.replace('''f"{part['depth_m']} m at {part['added_volume_m3']:.3f} m³"''','''f"{n2} intermediate states"''')
            return result
        enlarge.style=style
        src=(W/'work/atlas.py').read_text('utf8')
        re('width_limit_mm=8.',f'width_limit_mm={limit}.')
        re('np.linspace(0,width_limit,5)','np.linspace(0,width_limit,5)')
        pkg={'__name__':'new_atlas'};exec(compile(src,'atlas.py','exec'),pkg)
        pkg['draw'](key)
    if 'gif' in sys.argv:
        src=(W/'work/movie_en.py').read_text('utf8')
        for old,new in [(' / 45',' / 51'),('==45','==51'),('0,8,512',f'0,{limit},512'),('(0,8,0,1)',f'(0,{limit},0,1)'),('np.arange(9)',f'np.arange(0,{limit}+1,2)'),('max()<=8',f'max()<={limit}'),('vmax=8',f'vmax={limit}'),('1950,1971,1992,1998,2016,2022,2049,2082,2100','1950,1977,1998,2013,2022,2025,2031,2046,2073,2100'),('if r[\'depth_m\'] in (1950,1998,2019,2022,2034,2040,2043,2061,2064,2070,2100):','if True:')]:
            re(old,new)
        pkg={'__name__':'new_film'};exec(compile(src,'movie_en.py','exec'),pkg)
        pkg['make'](key)

