"""Leshan 1.x management API adapter for task resources."""
import json
from urllib.parse import quote
from urllib.request import Request, urlopen


class LeshanTransport:
    def __init__(self, base_url, endpoints):
        self.base = base_url.rstrip("/") + "/api/clients/"
        self.endpoints = endpoints

    def request(self, resource, payload=None):
        url = self.base + quote(self.endpoints[resource.endpoint], safe="") + resource.path
        if payload is None:
            url += "?format=TEXT"
        request = Request(url, data=payload, headers={"Content-Type": "text/plain"})
        with urlopen(request, timeout=40) as response:
            result = json.load(response)
        if result.get("success") is not True or result.get("valid") is not True:
            raise RuntimeError(f"LwM2M {resource.path}: {result}")
        return result

    def read(self, resource):
        return json.loads(self.request(resource)["content"]["value"])

    def execute(self, resource, arguments):
        # Numeric LwM2M Execute arguments, completed before the response is sent.
        payload = ",".join(f"{key}='{float(value):.17g}'" for key, value in sorted(arguments.items()))
        self.request(resource, payload.encode("ascii"))

    def close(self):
        pass
