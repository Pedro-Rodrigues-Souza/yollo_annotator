"""Registro de classes de rotulagem."""

from __future__ import annotations


class ClassRegistry:
    """Mantem a lista de nomes de classes usadas nas anotacoes."""

    def __init__(self, names: list[str] | None = None) -> None:
        """Inicia com os nomes informados ou ['objeto'] se vazio/None."""
        if names:
            self._names: list[str] = list(names)
        else:
            self._names = ["objeto"]

    def names(self) -> list[str]:
        """Retorna uma copia da lista de nomes."""
        return list(self._names)

    def count(self) -> int:
        """Quantidade de classes registradas."""
        return len(self._names)

    def name(self, class_id: int) -> str:
        """Nome da classe pelo id; 'classe_{id}' se fora do intervalo."""
        if 0 <= class_id < len(self._names):
            return self._names[class_id]
        return f"classe_{class_id}"

    def add(self, name: str) -> int:
        """Adiciona uma classe e retorna seu id; ignora duplicata retornando o id existente."""
        existing = self.index_of(name)
        if existing != -1:
            return existing
        self._names.append(name)
        return len(self._names) - 1

    def set_names(self, names: list[str]) -> None:
        """Substitui toda a lista de nomes (vazia vira ['objeto'])."""
        if names:
            self._names = list(names)
        else:
            self._names = ["objeto"]

    def index_of(self, name: str) -> int:
        """Indice do nome informado ou -1 se nao existir."""
        try:
            return self._names.index(name)
        except ValueError:
            return -1
