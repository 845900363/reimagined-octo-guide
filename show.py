# 把 plot 改成 plotting
from ultralytics.utils.plotting import plot_results

csv_path = r"F:\py\BUAA_Project\runs\train\Exp_P3P4_Stage2_Full\results.csv"
plot_results(file=csv_path)
print("✅ 画图成功！")