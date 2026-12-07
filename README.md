# SeqIrrad

**Sequential Ray Tracing for Irradiance Verification · 序列式辐照度验证内核**

SeqIrrad traces rays through a prescribed sequence of optical interfaces and measures irradiance on a detector. It supports refraction, specular reflection, finite apertures, Sobol sampling and native-pixel power accounting. All lengths are in millimetres. The reference model uses ideal geometrical transmission. Diffraction, polarization and Fresnel losses are outside its scope.

**Authors** · Peng Wang, Tong Yang, Lei Yang and Hongbo Xie  
Key Laboratory of Opto-electronic Information Technology, Ministry of Education, School of Precision Instrument and Opto-electronics Engineering, Tianjin University, Tianjin 300072, China.

## Install and run

From the repository root with Python 3.11 or later, run the following in a Python environment of your choice. The installation uses NumPy, SciPy and Matplotlib.

```sh
python -m pip install .
seqirrad slab --power 14 --pixels 128 --out results/slab
python examples/oblique_slab.py
python -m unittest discover -s tests -v
```

The first command after installation emits 16,384 equal-power rays through a 5 mm parallel glass slab at 20° incidence. The exit angle equals the launch angle. The analytic detector displacement is `30 tan(20°) + 5 tan(asin(sin(20°)/1.5))` mm along x. The program checks every hit against that result and verifies that the detector captured all incident power. The second example shows how to use the same interface directly from Python. [Analytic example](examples/oblique_slab.py)

## Reading the detector

The CLI writes `summary.json`, `irradiance.png` and `detector.npz` to the directory given by `--out`. Reusing the directory replaces these three outputs. In the NPZ, `counts[y, x]` records ray counts, `power_fraction` is counts divided by **all launched rays**, and `irradiance_per_mm2` divides that fraction by the pixel area. Multiply the last array by the incident power in watts to obtain W/mm². Pixel edges are stored in millimetres, in ascending order. Increasing row index means increasing y. The sum of pixel fractions equals the detector capture fraction. The summary distinguishes invalid rays from successfully traced rays outside the detector.

## Python interface

- `Interface(intersect, n_in, n_out, mode)` specifies an interface in traversal order. For a batch of positions and unit directions, the callback returns **one distance and one normal per ray** (or a shared normal). Choose the first physical, forward intersection of the requested surface; return infinity for a miss. `plane(point, normal, radius=None)` supplies an analytic implementation. Both normals and positions use the same global frame.
- `trace_sequence(origins, directions, interfaces, detector_z=...)` traces that sequence to an XY detector. Its result keeps the incident indexing and provides `valid`, `status`, `target_xy` and `k_out`. Use `valid` when reading exit directions. For a single **known** surface hit and an arbitrarily oriented detector, use `trace_surface`.
- `seqirrad.surfaces` evaluates continuous planar and spherical compact radial basis functions and derivatives. Surface evaluation can be used by user-defined intersection callbacks.
- `Detector`, `sobol_pixels` and `conservative_pixels` support target comparisons. The latter uses the original source mesh connectivity and rejects folded triangles. These comparison APIs scale irradiance to the mean over a user-specified target area; their returned `energy` values are incident-power fractions. The CLI's NPZ uses per-mm² irradiance as specified above.

## 实验 5：从外部读取已设计的面形

公开仓库自带的平板算例可独立运行。持有实验 5 数值模型的用户可以用下面的命令载入自己的文件。三个路径分别指向配对的 S1 NURBS、S2 球面 CSRBF 和含四条解析边界的几何 JSON。模型文件与原始目标图由使用者自行保管。将引号中的示例路径换成实际路径。

```sh
seqirrad exp05 --s1 "/path/to/s1_nurbs.npz" --s2 "/path/to/s2_optimized.npz" --geometry "/path/to/nominal_geometry.json" --power 10 --out results/exp05
```

程序核对 S1 内记录的 S2 文件指纹，按 S1 → S2 → 目标面的顺序追迹。S2 的内外分区分别求交，按物理口径选首交，使用原核函数细化交点和法向，并检查接缝侧壁与再入射。适配器的坐标约定是源面 z = −30 mm，均匀平行入瞳直径 6 mm，出射参考球心为原点，目标面 z = 100 mm，折射率为空气 1、玻璃 1.5。几何 JSON 中的四对系数按从内到外的顺序给出 `r(θ)=a+b cos(6θ)`。这组固定参数属于实验 5 适配器，通用接口由调用者提供光路。

`--power 10` 发射 1,024 条光线，适合检查面形及环境。用 `--power 22 --seed 5230612` 可发射 4,194,304 条独立等功率光线。输出包括探测器辐照度、各追迹状态计数及落入两个解析亮环的入射功率比例。计算蝶翼灰度 NRMSE 还需要对应的目标灰度数据。依赖版本参考见 [验证环境](requirements-validation.txt)。

## Citation and license

For a publication, cite the authors, **SeqIrrad**, and the version used. GitHub can generate a software citation from [CITATION.cff](CITATION.cff). The license applies to the code and included analytic example. Dependencies retain their own licenses. [MIT License](LICENSE)
