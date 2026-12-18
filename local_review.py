"""Serve the local research preview on loopback. No query images are persisted."""
from http.server import HTTPServer, BaseHTTPRequestHandler
import argparse
import base64
import json
import numpy as np
from pathlib import Path
import torch
from blend_model import ReviewModel


def display_threshold(model):
    path=model.root/'thresholds.json'
    if not path.exists():
        path=Path(__file__).resolve().parent/'reports/convnext-blend/shortlists/thresholds.json'
    if not path.is_file():
        raise ValueError('Adaptive display calibration is missing. Run the project launcher with the ConvNeXt bundle.')
    rule=json.loads(path.read_text())
    if (rule['weights']!=model.info['hashes'] or rule['temperatures']!=model.temps
            or rule['labels']!=model.labels):
        raise ValueError('The adaptive display requires the matching ConvNeXt blend.')
    return rule['entropy']


def classify(model,blob,threshold=None):
    choices,logits=model.predict(blob)
    expanded=False
    if threshold is not None:
        scaled=logits.astype(float)/model.temps[-1]
        p=np.exp(scaled-scaled.max())
        p/=p.sum()
        expanded=bool(-(p*np.log(p.clip(min=1e-300))).sum()>=threshold)
    for item,photo in zip(choices,model.references(choices)):
        item['photo']='data:image/png;base64,'+base64.b64encode(photo).decode()
    return dict(choices=choices,review=True,expanded=expanded)

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(30)

    def reply(self,body,kind='application/json',code=200):
        if kind=='application/json':body=json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def trusted(self):
        host=self.headers.get('Host','')
        return host.split(':')[0] in ('localhost','127.0.0.1') and self.headers.get('Origin','http://'+host)=='http://'+host

    def do_GET(self):
        if not self.trusted():return self.reply({},code=403)
        if self.path=='/':return self.reply(self.server.page,'text/html; charset=utf-8')
        if self.path=='/labels':return self.reply(self.server.model.labels)
        self.reply({},code=404)

    def do_POST(self):
        if not self.trusted() or self.headers.get('X-Review')!='1':return self.reply({},code=403)
        if self.path!='/classify':return self.reply({},code=404)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<=32*1024**2:raise ValueError('Choose an image up to 32 MiB.')
            self.reply(classify(self.server.model,self.rfile.read(n),self.server.threshold))
        except ValueError as e:
            self.reply(dict(error=str(e)),code=400)
        except Exception:
            self.reply(dict(error='Prediction failed. Check the local model files.'),code=500)

    def log_message(self,*args):pass


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--port',type=int,default=8765)
    p.add_argument('--adaptive',action='store_true',help='Open ranks four and five for higher entropy crops')
    p.add_argument('--bundle',type=Path,default=Path(__file__).resolve().parent)
    args=p.parse_args()
    torch.set_num_threads(2)
    with HTTPServer(('127.0.0.1',args.port),Handler) as server:
        server.model=ReviewModel(args.bundle)
        title={'resnet18':'ResNet-18','convnext_tiny':'ConvNeXt-Tiny'}[server.model.arch]
        server.threshold=display_threshold(server.model) if args.adaptive else None
        page=Path(__file__).with_name('review.html')
        server.page=page.read_text().replace('ResNet-18 + DINOv2',title+' + DINOv2').encode()
        print('Ready at http://127.0.0.1:'+str(server.server_port),flush=True)
        try:
            server.serve_forever()
        finally:
            server.model.close()
