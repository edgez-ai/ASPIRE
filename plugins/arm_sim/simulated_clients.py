"""Loopback NoSec simulation clients for the R1 workcell's LwM2M 1.0 profile."""
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import json
from pathlib import Path
import re
from urllib.parse import urlencode, urlsplit

import aiocoap as coap
from aiocoap import resource
import cv2

from network_arm import LANDMARKS
from r1_dimensions import load_dimensions
from r1_observer import ArmObserver
from r1_seven import DIMENSIONS, FRAME, SECOND_FRAME, GRIP, REV, STATE, TARGET, Simulation, scene


class Read(resource.Resource):
    def __init__(self, read, *, binary=False):
        super().__init__()
        self.read = read
        self.binary = binary

    async def render_get(self, request):
        fmt = 42 if self.binary else 0
        if request.opt.accept not in (None, fmt):
            return coap.Message(code=coap.NOT_ACCEPTABLE)
        value = self.read()
        payload = value if self.binary else json.dumps(value, allow_nan=False).encode()
        return coap.Message(payload=payload, content_format=fmt)


class Execute(resource.Resource):
    def __init__(self, execute, indices):
        super().__init__()
        self.execute = execute
        self.indices = indices

    async def render_post(self, request):
        if request.opt.content_format not in (None, 0):
            return coap.Message(code=coap.UNSUPPORTED_CONTENT_FORMAT)
        try:
            values = {}
            for field in request.payload.decode("ascii").split(","):
                match = re.fullmatch(r"(\d+)='([^']+)'", field)
                if not match or int(match[1]) in values:
                    raise ValueError("Invalid or duplicate Execute argument")
                values[int(match[1])] = float(match[2])
            if values.keys() != self.indices:
                raise ValueError("Incorrect Execute arguments")
            self.execute(values)
        except (UnicodeError, ValueError) as err:
            return coap.Message(code=coap.BAD_REQUEST, payload=str(err).encode())
        return coap.Message(code=coap.CHANGED)


@asynccontextmanager
async def registered(server, endpoint, resources):
    site = resource.Site()
    objects = set()
    for path, handler in resources.items():
        parts = path.strip("/").split("/")
        site.add_resource(tuple(parts), handler)
        objects.add("/" + "/".join(parts[:2]))
    ctx = await coap.Context.create_server_context(site, transports=["simple6"])
    location = None
    try:
        async def register():
            query = urlencode(dict(ep=endpoint, lt=300, lwm2m="1.0", b="U"))
            links = ",".join(f"<{path}>" for path in sorted(objects))
            req = coap.Message(code=coap.POST, uri=f"{server}/rd?{query}",
                               content_format=40, payload=links.encode())
            response = await ctx.request(req).response
            if response.code != coap.CREATED or not response.opt.location_path:
                raise RuntimeError(f"Registration failed for {endpoint}: {response.code}")
            return server + "/" + "/".join(response.opt.location_path)

        location = await register()

        async def renew():
            nonlocal location
            while True:
                await asyncio.sleep(150)
                response = await ctx.request(coap.Message(code=coap.POST, uri=location)).response
                if response.code == coap.NOT_FOUND:
                    location = await register()
                elif response.code != coap.CHANGED:
                    raise RuntimeError(f"Registration update failed: {response.code}")

        yield renew
    finally:
        try:
            if location:
                await asyncio.wait_for(ctx.request(coap.Message(code=coap.DELETE, uri=location)).response, 3)
        finally:
            await ctx.shutdown()


async def serve(server, arm_name, camera_name, dimensions=None):
    address = urlsplit(server)
    if address.scheme != "coap" or address.hostname not in ("127.0.0.1", "::1", "localhost"):
        raise ValueError("The simulated NoSec client uses a loopback CoAP server")
    if arm_name == camera_name or not arm_name or not camera_name:
        raise ValueError("Two distinct endpoint names are required")
    calibration = load_dimensions(dimensions)
    sim = Simulation(scene(Path("outputs/r1-assets") / REV, calibration))
    observer = ArmObserver(sim)

    def jpeg(resource):
        ok, data = cv2.imencode(".jpg", cv2.cvtColor(sim.read(resource), cv2.COLOR_RGB2BGR))
        if not ok:
            raise RuntimeError("Camera encoding failed")
        return data.tobytes()

    arm = {TARGET.path: Execute(lambda a: sim.execute(TARGET, a), set(range(7))),
           GRIP.path: Execute(lambda a: sim.execute(GRIP, a), {0}),
           STATE.path: Read(lambda: sim.read(STATE)),
           DIMENSIONS.path: Read(lambda: sim.read(DIMENSIONS))}
    camera = {FRAME.path: Read(lambda: jpeg(FRAME), binary=True),
              SECOND_FRAME.path: Read(lambda: jpeg(SECOND_FRAME), binary=True),
              LANDMARKS.path: Read(observer.landmarks)}
    try:
        async with AsyncExitStack() as stack:
            renewals = []
            for name, handlers in ((arm_name, arm), (camera_name, camera)):
                renewals.append(await stack.enter_async_context(registered(server.rstrip("/"), name, handlers)))
            print(f"Registered {arm_name} and {camera_name}", flush=True)
            await asyncio.gather(*(renew() for renew in renewals))
    finally:
        observer.close()
        sim.close()
