"""Read-only diagnostic of image.Image load options on the connected CanMV."""
import serial
import time
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--port', default='COM3')
parser.add_argument('--path', required=True, help='Existing PNG path on board; no files are uploaded')
args = parser.parse_args()
code = '''
import image,sys
print('IMAGE_API',dir(image.Image))
for label, kwargs in [('default',{}),('rgb888',{'format':image.RGB888})]:
    try:
        im=image.Image(p,**kwargs)
        print('LOAD_RESULT',label,im.format(),im.width(),im.height())
        converted=im.to_rgb888()
        a=converted.to_numpy_ref()
        print('PIXELS',label,[int(a[200,i,c]) for i in range(10) for c in range(3)])
        del a,converted
        del im
    except Exception as e:
        print('LOAD_ERROR',label,type(e).__name__,e)
print('PROBE_DONE')
'''

with serial.Serial(args.port, 2_000_000, timeout=.25, write_timeout=3) as connection:
    connection.write(b'\x03\x03')
    time.sleep(1)
    connection.reset_input_buffer()
    # Paste mode avoids the friendly REPL's long single-line input limit.
    connection.write(b'\x05')
    time.sleep(.3)
    for line in ("p=" + repr(args.path) + "\n" + code).splitlines():
        connection.write((line + '\n').encode())
        time.sleep(.03)
    connection.write(b'\x04')
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        line = connection.readline().decode('utf-8', errors='replace').strip()
        if line:
            print(line, flush=True)
        if line == 'PROBE_DONE':
            break
    else:
        raise RuntimeError('No complete loader probe response')
