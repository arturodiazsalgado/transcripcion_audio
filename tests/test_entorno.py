"""Pruebas de detección sin necesidad de instalar modelos, drivers ni DLL reales."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import entorno


class EntornoWindows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.shared = (self.base / 'Microsoft/WinGet/Packages/Gyan.FFmpeg.Shared_Microsoft.Winget.Source_8wekyb3d8bbwe'
                       / 'ffmpeg-9.1-full_build-shared/bin')
        self.static = self.base / 'static'
        self.archivos(self.static, 'ffmpeg.exe', 'ffprobe.exe')
        self.env = {'LOCALAPPDATA':str(self.base), 'ProgramFiles':str(self.base),
                    'PATH':str(self.static)}
        for parche in (
            patch.dict(os.environ, self.env, clear=True),
            patch.object(entorno, '_WINDOWS', True),
            patch.object(entorno, '_DLL_HANDLES', {}),
            patch.object(os, 'add_dll_directory', create=True, side_effect=lambda _: object()),
            patch.object(entorno.shutil, 'which', side_effect=lambda n: str(Path(os.get_exec_path()[0])/(n+'.exe'))),
        ):
            parche.start()
            self.addCleanup(parche.stop)
        entorno.configurar_entorno.cache_clear()
        self.addCleanup(entorno.configurar_entorno.cache_clear)

    def archivos(self, carpeta, *nombres):
        carpeta.mkdir(parents=True, exist_ok=True)
        for nombre in nombres:
            (carpeta/nombre).touch()

    def instalar(self, carpeta):
        self.archivos(carpeta, 'ffmpeg.exe','ffprobe.exe','avutil-61.dll','avcodec-63.dll',
                      'avformat-63.dll','swresample-7.dll')

    def test_estatico_no_sirve(self):
        with self.assertRaisesRegex(RuntimeError, 'Shared'):
            entorno.configurar_entorno()

    def test_cpu_y_repeticion(self):
        self.instalar(self.shared)
        os.environ['CUDA_BIN'] = 'inexistente'
        for _ in range(3):
            info = entorno.configurar_entorno()
        self.assertEqual(Path(info['ffmpeg']).parent, self.shared)
        self.assertEqual(os.get_exec_path(), [str(self.shared),str(self.static)])
        self.assertEqual(len(entorno._DLL_HANDLES),1)
        self.assertEqual(os.add_dll_directory.call_count,1)

    def test_path_compartido(self):
        otra = self.base / 'ruta con espacios'
        self.instalar(otra)
        os.environ['PATH'] += os.pathsep + str(otra)
        self.assertEqual(entorno._ffmpeg_windows(), otra)

    def test_ruta_explicita(self):
        self.instalar(self.shared)
        otra = self.base / 'elegida'
        self.instalar(otra)
        os.environ['FFMPEG_SHARED'] = str(otra)
        self.assertEqual(entorno._ffmpeg_windows(),otra)
        os.environ['FFMPEG_SHARED'] = 'relativa'
        with self.assertRaisesRegex(RuntimeError, 'FFMPEG_SHARED'):
            entorno._ffmpeg_windows()

    def test_cuda_doble(self):
        self.instalar(self.shared)
        cuda = self.base / 'NVIDIA GPU Computing Toolkit/CUDA'
        cudnn = self.base / 'NVIDIA/CUDNN/v9.29/bin'
        self.archivos(cuda/'v12.6/bin','cublas64_12.dll')
        self.archivos(cuda/'v13.0/bin','cublas64_13.dll')
        self.archivos(cudnn/'12.9/x64','cudnn64_9.dll')
        self.archivos(cudnn/'13.5/x64','cudnn64_9.dll')
        os.environ['CUDA_PATH']=str(cuda/'v13.0')
        os.environ['PATH']+=os.pathsep+str(cudnn/'13.5/x64')
        entorno.configurar_entorno(cuda=False)
        info=entorno.configurar_entorno(cuda=True)
        self.assertEqual(info['CUDA_BIN'],str(cuda/'v12.6/bin'))
        self.assertEqual(info['CUDNN_BIN'],str(cudnn/'12.9/x64'))
        self.assertEqual(os.get_exec_path()[:3],list(map(str,[self.shared,cuda/'v12.6/bin',cudnn/'12.9/x64'])))
        self.assertEqual(os.add_dll_directory.call_count,3)
        gpu=SimpleNamespace(get_cuda_device_count=lambda:1,get_supported_compute_types=lambda d:{'int8_float16'})
        with patch.dict('sys.modules',ctranslate2=gpu):
            entorno.verificar_cuda_asr()
            gpu.get_cuda_device_count=lambda:0
            with self.assertRaisesRegex(RuntimeError,'GPU'):
                entorno.verificar_cuda_asr()

    def test_sin_cuda(self):
        self.instalar(self.shared)
        self.archivos(self.base/'NVIDIA/CUDNN/v9.29/bin/13.5/x64','cudnn64_9.dll')
        with self.assertRaisesRegex(RuntimeError, 'CUDA_BIN, CUDNN_BIN'):
            entorno.verificar_cuda_asr()
        self.assertTrue(entorno.configurar_entorno()['ffmpeg'])

    def test_cudnn_explicita_para_cuda_incompatible(self):
        self.instalar(self.shared)
        ruta = self.base / "CUDA-13.2" / "bin"
        self.archivos(ruta, "cudnn64_9.dll")
        os.environ["CUDNN_BIN"] = str(ruta)
        with self.assertRaisesRegex(RuntimeError, "CUDA 13"):
            entorno.configurar_entorno(cuda=True)
        self.assertTrue(entorno.configurar_entorno()["ffmpeg"])

    def test_version_numerica(self):
        for version in ['9.9','9.10']:
            self.instalar(self.base/'Microsoft/WinGet/Packages/Gyan.FFmpeg.Shared_A'/f'ffmpeg-{version}/bin')
        self.assertIn('9.10',str(entorno._ffmpeg_windows()))


class EntornoPosix(unittest.TestCase):
    def test_no_modifica_path(self):
        with patch.object(entorno,'_WINDOWS',False), patch.object(entorno.shutil,'which',side_effect=lambda n:'/usr/bin/'+n):
            entorno.configurar_entorno.cache_clear()
            self.addCleanup(entorno.configurar_entorno.cache_clear)
            antes=os.environ['PATH']
            self.assertEqual(entorno.configurar_entorno()['ffprobe'],'/usr/bin/ffprobe')
            self.assertEqual(antes,os.environ['PATH'])

    def test_falta_ffprobe(self):
        with patch.object(entorno,'_WINDOWS',False), patch.object(entorno.shutil,'which',side_effect=['/usr/bin/ffmpeg',None]):
            entorno.configurar_entorno.cache_clear()
            self.addCleanup(entorno.configurar_entorno.cache_clear)
            with self.assertRaisesRegex(RuntimeError,'ffprobe'):
                entorno.configurar_entorno()


if __name__=='__main__':
    unittest.main()
