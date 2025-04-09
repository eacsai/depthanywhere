import sympy as sp
# 定义符号变量
W, H, pi, x, y, z = sp.symbols('W H pi x y z')

# 定义一个多元函数，例如 f(x, y, z) = x^2 * y + y^2 * z + z^2 * x
f = (x**2+y**2+z**2) ** (0.5)

# 计算偏导数
f_x = sp.diff(f, x)  # 对 x 求偏导
f_y = sp.diff(f, y)  # 对 y 求偏导
f_z = sp.diff(f, z)  # 对 z 求偏导

# 输出结果
print(f"偏导数对 x: {f_x}")
print(f"偏导数对 y: {f_y}")
print(f"偏导数对 z: {f_z}")