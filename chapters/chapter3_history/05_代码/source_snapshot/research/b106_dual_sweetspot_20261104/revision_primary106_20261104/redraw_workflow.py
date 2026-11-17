from pathlib import Path
REV=Path(__file__).resolve().parent;BASE=REV.parent
src=BASE/'extra_engineering_figures.py'
code=src.read_text('utf-8').split('def mismatch():')[0]
code=code.replace('逐层匹配：接触产能势与空间叠合\\n近井接触单列，非负拟合 + 深度分块检验',
 '主要匹配指标：$P_p=\\\\sum_K A_{p,K}g_K$\\n106 例主样本 · 连续初筛与阈值敏感性')
code=code.replace('实际缝形的三维产能\\n用于验证与条件排序','三维实际产能与逐格净入流\\n检验排序及分区供液贡献')
ns={'__file__':str(src),'__name__':'revised_workflow'}
exec(compile(code,str(src),'exec'),ns)
ns['c'].FIG=REV/'figures';ns['workflow']()
