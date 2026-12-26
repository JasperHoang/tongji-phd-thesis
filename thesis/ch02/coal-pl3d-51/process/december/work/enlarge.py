"""Keep the audited chart layout, enlarge and shorten labels for slide projection."""
def style(src):
    def rep(a,b):
        nonlocal src
        assert a in src,a
        src=src.replace(a,b)
    rep('font_scale=1.16','font_scale=1.55')
    rep('strata_in=.62, track_in=1.36, right_in=.72, main_in=4.25','left_in=.79, strata_in=.80, track_in=1.50, right_in=.9, main_in=4.25')
    rep('bottom_panel_in=1.55, top_in=.95, bottom_margin_in=.85, row_gap_in=.85','bottom_panel_in=1.52, top_in=1.04, bottom_margin_in=.82, row_gap_in=.82')
    rep('insets.inset_label = lambda name, depth: f"{name}\\nPerforation: {depth:.0f} m"','insets.inset_label = lambda name, depth: f"{name}\\n{depth:.0f} m"')
    rep('Maximum fracture width at each depth, $w(z)$, and representative geometries','Maximum width profiles and fracture geometry')
    rep('fontsize=8.,color=INK','fontsize=10.2,color=INK')
    rep('fontsize=9.)','fontsize=11.)')
    rep('fontsize=11.', 'fontsize=13.')
    rep('fontsize=11,color=INK', 'fontsize=13,color=INK')
    rep('Strata /\\nlithology','Rock\\ntype')
    rep('fontsize=10.', 'fontsize=12.')
    rep('fontsize=12.2','fontsize=10.8')
    rep('Layer static $E$','Static $E$')
    rep('bbox_to_anchor=(1,1.01)','bbox_to_anchor=(1,1.04)')
    rep('Fracture length / height (m)','Length or height (m)')
    rep('(c) Length and height versus perforation depth','(c) Fracture length and height')
    rep('ncol=2,fontsize=8.5','ncol=2,fontsize=11.5')
    rep('fontsize=8.3,frameon=True,handlelength=1.8,borderpad=.65','fontsize=11.2,frameon=False,handlelength=1.55,borderpad=.25,labelspacing=.62')
    rep('Width profile: $w(z)$ (mm)','Width $w(z)$ (mm)')
    rep('Perforation depth (1:1)','Perforation depth')
    rep('Maximum width along the wellbore','Wellbore peak width')
    rep('Two width peaks along the wellbore','Two wellbore peaks')
    rep('Target coal (red strip)','Target coal seam')
    rep('Layer-stress background','Layer stress')
    rep('s=21,edgecolors','s=40,edgecolors')
    rep('ms=3,label=label','ms=4.0,label=label')
    rep('fig.text(.025,.99,"(a) Stratigraphy and near-well geomechanics",va="top",fontsize=12.,color=INK)','fig.text(.022,.991,"(a) Stratigraphy and wellbore stress",va="top",fontsize=14.,color=INK)')
    a=src.index('    lead=f"Native PL3D')
    b=src.index('    fig.canvas.draw()',a)
    src=src[:a]+'''
    assert n1==0
    fig.text(.193,.019,f"PL3D reached 3.6 m³ at {n0} of 45 depths.",fontsize=11.4,color=INK,ha='left',va='center')
    if n2:
        fig.add_artist(Line2D([.532],[.019],transform=fig.transFigure,marker="v",ms=7,ls="none",color='#69489a'))
        part=next(row for row in dataset if row['category']=='partial')
        fig.text(.545,.019,f"{part['depth_m']} m at {part['added_volume_m3']:.3f} m³",fontsize=11.4,color=INK,ha='left',va='center')
    fig.add_artist(Line2D([.738],[.019],transform=fig.transFigure,marker="s",ms=6.8,ls="none",color='#343e48'))
    fig.text(.751,.019,"1998 m retained at 3.526 m³",fontsize=11.4,color=INK,ha='left',va='center')
    cax=fig.add_axes([.754,.94,.188,.017])
    cax.imshow(np.linspace(0,width_limit,512).reshape(1,-1),aspect='auto',cmap='jet',extent=(0,width_limit,0,1),origin='lower')
    cax.set_yticks([]);cax.set_xticks(np.linspace(0,width_limit,5))
    cax.tick_params(length=3,labelsize=11.5,pad=2,colors=INK)
    cax.set_title("Fracture width (mm)",color=INK,fontsize=13,pad=4)
    for sp in cax.spines.values():sp.set_linewidth(.6);sp.set_color('#6e808d')
    ax_b.set_title("(b) Maximum width profiles and fracture geometry",fontsize=14,color=INK,loc="left",pad=6)
    ax_s.yaxis.labelpad=6
    ax_c.xaxis.labelpad=2
'''+src[b:]
    return src

