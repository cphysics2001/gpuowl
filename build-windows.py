"""Run from a VS x64 Developer Prompt: python build-windows.py opencl|cuda.
OpenCL: set OPENCL_ROOT to an SDK containing include/CL and lib/OpenCL.lib.
CUDA: set CUDA_PATH to CUDA 13.2, or CUDA_REDIST to the extracted redistributables.
Uses static C/C++ and CUDA compiler runtimes; GPU drivers remain external.
"""
import os,sys,json,subprocess,xml.etree.ElementTree as ET
from pathlib import Path
ROOT=Path(__file__).resolve().parent
backend=sys.argv[1].lower();assert backend in ('cuda','opencl')
out=ROOT/('build-windows-'+backend);out.mkdir(exist_ok=True)
headers=sorted((ROOT/'src/cuda').glob('*.cuh'))+sorted((ROOT/'src/cl').glob('*.cl'))
lines=['#include <vector>','static const std::vector<const char*> CL_FILES{']
for f in headers:
 lines.extend(json.dumps(line+'\n',ensure_ascii=True) for line in f.read_text(encoding='utf-8').splitlines());lines.append(',')
lines+=['};','static const std::vector<const char*> CL_FILE_NAMES{'+','.join(json.dumps(f.name) for f in headers)+'};',
 'const std::vector<const char*>& getClFileNames(){return CL_FILE_NAMES;}',
 'const std::vector<const char*>& getClFiles(){return CL_FILES;}']
(ROOT/'src/bundle.cpp').write_text('\n'.join(lines)+'\n',encoding='utf-8')
(ROOT/'src/version.inc').write_text('"ntt-7ee576c-wavefront-research-810"\n')
ns={'m':'http://schemas.microsoft.com/developer/msbuild/2003'}
units=[ROOT/e.attrib['Include'].replace('\\','/') for e in ET.parse(ROOT/'PRPLL.vcxproj').findall('.//m:ItemGroup/m:ClCompile',ns)
 if backend=='cuda' or '/cuda/' not in e.attrib['Include'].replace('\\','/')]
inc=[];libs=[];libdirs=[]
if backend=='opencl':
 sdk=Path(os.environ['OPENCL_ROOT']);inc=[sdk/'include'];libdirs=[sdk/'lib',sdk/'lib/x86_64',sdk/'lib/x64'];libs=['OpenCL.lib']
else:
 roots=list(Path(os.environ['CUDA_REDIST']).glob('*-archive')) if 'CUDA_REDIST' in os.environ else [Path(os.environ['CUDA_PATH'])]
 inc=[ROOT/'src/cuda']+[p/'include' for p in roots];libdirs=[p/'lib/x64' for p in roots]
 libs=['cuda.lib','nvrtc_static.lib','nvrtc-builtins_static.lib','nvptxcompiler_static.lib','Ws2_32.lib']
compiler=['cl','/nologo','/c','/O2','/GL','/std:c++20','/EHsc','/MT','/utf-8','/MP2','/DNDEBUG','/DWIN32','/DWIN64','/D_CONSOLE',
 '/D_CRT_SECURE_NO_WARNINGS','/DNOMINMAX','/DWINVER=0x0601','/D_WIN32_WINNT=0x0601','/Fo'+str(out)+'\\']
if backend=='cuda':compiler+=['/DCUDA_BACKEND']
# Use relative translation units, and remap header __FILE__ paths as well.
# MSVC requires deterministic mode for /pathmap to take effect.
compiler+=['/experimental:deterministic','/pathmap:'+str(ROOT)+'=.']
compiler+=['/I'+str(p.relative_to(ROOT) if p.is_relative_to(ROOT) else p) for p in inc]
compiler+=[str(p.relative_to(ROOT)) for p in units]
linker=['link','/nologo','/LTCG','/OPT:REF','/OPT:ICF','/MACHINE:X64','/SUBSYSTEM:CONSOLE,6.01','/OUT:'+str(out/'prpll.exe')]
linker += ['/LIBPATH:'+str(p) for p in libdirs]+[str(out/(p.stem+'.obj')) for p in units]+libs
linker += ['kernel32.lib','user32.lib','advapi32.lib','shell32.lib','ole32.lib','oleaut32.lib','uuid.lib']
for cmd in [compiler,linker]:
 r=subprocess.run(cmd,cwd=ROOT)
 if r.returncode:sys.exit(r.returncode)
# Reject a release binary if this build directory survived source path mapping.
binary=(out/'prpll.exe').read_bytes()
for path in (str(ROOT),ROOT.as_posix()):
 for encoding in ('utf-8','utf-16le'):
  if path.encode(encoding) in binary:
   raise RuntimeError('Absolute build directory found in executable')
print(out/'prpll.exe')
